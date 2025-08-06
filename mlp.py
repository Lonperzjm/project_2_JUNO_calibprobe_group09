import argparse
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
from tqdm import tqdm
import h5py

class PhotonPropagationMLP(nn.Module):
    """
    光子传播MLP模型
    输入: 顶点坐标(x,y,z) + PMT几何信息
    输出: 每个PMT的PE时间分布参数
    
    物理逻辑：
    x (输入) = 顶点坐标 + 所有PMT的几何信息
    y (输出) = 每个PMT的PE时间分布
    f (传播函数) = 本模型
    """
    def __init__(self, num_pmts, hidden_size=256, num_layers=4):
        super().__init__()
        self.num_pmts = num_pmts
        
        # 顶点特征处理：(x,y,z) -> embedding
        self.vertex_encoder = nn.Sequential(
            nn.Linear(3, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # PMT几何特征处理：每个PMT的 [x,y,z,theta,phi] -> embedding
        self.pmt_encoder = nn.Sequential(
            nn.Linear(5, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 顶点-PMT相互作用网络
        layers = []
        input_size = hidden_size  # vertex + pmt features
        
        for i in range(num_layers):
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            input_size = hidden_size
        
        # 输出层：每个PMT预测 [PE强度, 平均时间]
        layers.append(nn.Linear(hidden_size, 2))
        
        self.interaction_net = nn.Sequential(*layers)
        
    def forward(self, vertex_pos, pmt_features):
        """
        Args:
            vertex_pos: [batch_size, 3] 顶点坐标
            pmt_features: [batch_size, num_pmts, 5] 每个PMT的特征
        Returns:
            pe_intensity: [batch_size, num_pmts] 每个PMT的PE强度预测
            pe_time: [batch_size, num_pmts] 每个PMT的平均到达时间预测
        """
        batch_size = vertex_pos.size(0)
        
        # 编码顶点特征
        vertex_emb = self.vertex_encoder(vertex_pos)  # [batch_size, hidden_size//2]
        
        # 编码每个PMT的特征
        pmt_emb = self.pmt_encoder(pmt_features)  # [batch_size, num_pmts, hidden_size//2]
        
        # 将顶点特征广播到所有PMT
        vertex_emb_expanded = vertex_emb.unsqueeze(1).repeat(1, self.num_pmts, 1)
        
        # 拼接顶点和PMT特征
        combined_features = torch.cat([vertex_emb_expanded, pmt_emb], dim=2)
        
        # 通过交互网络预测每个PMT的响应
        output = self.interaction_net(combined_features)  # [batch_size, num_pmts, 2]
        
        # 分离强度和时间预测，保证非负
        pe_intensity = torch.nn.functional.softplus(output[:, :, 0])  # [batch_size, num_pmts]
        pe_time = torch.nn.functional.softplus(output[:, :, 1])       # [batch_size, num_pmts]
        
        return pe_intensity, pe_time

def load_pmt_geometry(geo_file):
    """
    加载PMT几何信息
    Returns:
        pmt_coords: [num_pmts, 3] PMT笛卡尔坐标
        pmt_angles: [num_pmts, 2] PMT球坐标角度 (theta, phi)
        channel_ids: [num_pmts] PMT通道ID
    """
    with h5py.File(geo_file, 'r') as f:
        geo_data = f['Geometry']
        
        channel_ids = []
        theta_vals = []
        phi_vals = []
        
        for entry in geo_data:
            channel_ids.append(entry[0])  # ChannelID
            theta_vals.append(entry[1])   # theta
            phi_vals.append(entry[2])     # phi
        
        channel_ids = np.array(channel_ids)
        theta = np.array(theta_vals)
        phi = np.array(phi_vals)
    
    # 转换球坐标到笛卡尔坐标
    r_pmt = 17700  # mm，JUNO探测器半径
    pmt_x = r_pmt * np.sin(theta) * np.cos(phi)
    pmt_y = r_pmt * np.sin(theta) * np.sin(phi)
    pmt_z = r_pmt * np.cos(theta)
    
    pmt_coords = np.column_stack([pmt_x, pmt_y, pmt_z])
    pmt_angles = np.column_stack([theta, phi])
    
    return pmt_coords, pmt_angles, channel_ids

def create_pmt_features(vertex_pos, pmt_coords, pmt_angles):
    """
    为每个PMT创建特征向量
    Args:
        vertex_pos: [3] 顶点坐标
        pmt_coords: [num_pmts, 3] PMT坐标
        pmt_angles: [num_pmts, 2] PMT角度
    Returns:
        pmt_features: [num_pmts, 5] PMT特征 [x,y,z,theta,phi]
    """
    # 归一化PMT坐标
    pmt_coords_norm = pmt_coords / 17700.0
    
    # 组合特征：归一化坐标 + 角度
    pmt_features = np.column_stack([
        pmt_coords_norm,  # [x,y,z] 归一化坐标
        pmt_angles       # [theta,phi] 角度
    ])
    
    return pmt_features

def create_training_data(table_s, table_t, pmt_coords, pmt_angles, channel_ids, max_samples=100):
    """
    创建符合物理逻辑的训练数据（简化版，减少样本数）
    
    输入逻辑：
    x = 顶点坐标 + 所有PMT的几何信息
    
    输出逻辑：
    y = 每个PMT的PE时间分布参数
    
    Returns:
        vertex_positions: [num_events, 3] 顶点坐标
        pmt_features_tensor: [num_events, num_pmts, 5] PMT特征
        pe_targets: [num_events, num_pmts] 每个PMT的PE计数目标
        time_targets: [num_events, num_pmts] 每个PMT的时间目标
    """
    # 处理空间数据
    x_s = table_s["x"].to_numpy()
    y_s = table_s["y"].to_numpy()
    nEV_s = table_s["nEV"].to_numpy()
    nPE_s = table_s["nPE"].to_numpy()
    
    # 处理时间数据
    x_t = table_t["x"].to_numpy()
    y_t = table_t["y"].to_numpy()
    t_t = table_t["t"].to_numpy()
    nEV_t = table_t["nEV"].to_numpy()
    nPE_t = table_t["nPE"].to_numpy()
    
    # 获取唯一的顶点位置，限制数量
    unique_positions = np.unique(np.column_stack([x_s, y_s]), axis=0)
    if len(unique_positions) > max_samples:
        # 随机选择subset
        indices = np.random.choice(len(unique_positions), max_samples, replace=False)
        unique_positions = unique_positions[indices]
    
    vertex_positions = []
    pmt_features_list = []
    pe_targets = []  # 每个PMT的PE计数
    time_targets = []  # 每个PMT的平均时间
    
    num_pmts = len(pmt_coords)
    
    print(f"Processing {len(unique_positions)} unique vertex positions...")
    print(f"Number of PMTs: {num_pmts}")
    
    for pos in unique_positions:
        vertex_pos = np.array([pos[0], pos[1], 0.0])  # z=0，假设在探测器中心平面
        
        # 创建PMT特征（相对于此顶点位置）
        pmt_features = create_pmt_features(vertex_pos, pmt_coords, pmt_angles)
        
        # 为每个PMT收集PE和时间数据
        pe_counts = np.zeros(num_pmts)
        avg_times = np.zeros(num_pmts)
        
        # 在时间数据中查找此位置的所有时间点
        mask = (np.abs(x_t - pos[0]) < 1e-6) & (np.abs(y_t - pos[1]) < 1e-6)
        times_at_pos = t_t[mask]
        npe_at_pos = nPE_t[mask]
        
        if len(times_at_pos) > 0:
            total_pe = np.sum(npe_at_pos)
            if total_pe > 0:
                # 计算加权平均时间
                weighted_time = np.sum(times_at_pos * npe_at_pos) / total_pe
                
                # 简化模型：根据距离分配PE到不同PMT
                distances = np.linalg.norm(pmt_coords - vertex_pos, axis=1)
                # 使用距离平方反比律 + 几何效应
                weights = 1.0 / (distances**2 + 1e3)  
                weights = weights / np.sum(weights)
                
                pe_counts = weights * total_pe
                # 时间 = 基础传播时间 + 一些随机性
                propagation_times = distances / 300.0  # 光速约300mm/ns
                avg_times = propagation_times + weighted_time
        
        vertex_positions.append(vertex_pos)
        pmt_features_list.append(pmt_features)
        pe_targets.append(pe_counts)
        time_targets.append(avg_times)
    
    # 转换为tensor，使用numpy数组避免性能警告
    vertex_positions = torch.tensor(np.array(vertex_positions), dtype=torch.float32)
    pmt_features_tensor = torch.tensor(np.array(pmt_features_list), dtype=torch.float32)
    pe_targets = torch.tensor(np.array(pe_targets), dtype=torch.float32)
    time_targets = torch.tensor(np.array(time_targets), dtype=torch.float32)
    
    print(f"Created training data:")
    print(f"  Vertex positions shape: {vertex_positions.shape}")
    print(f"  PMT features shape: {pmt_features_tensor.shape}")
    print(f"  PE targets shape: {pe_targets.shape}")
    print(f"  Time targets shape: {time_targets.shape}")
    
    return vertex_positions, pmt_features_tensor, pe_targets, time_targets

def train_mlp_model(model, vertex_positions, pmt_features, pe_targets, time_targets, 
                   epochs=100, lr=1e-3, batch_size=32):
    """
    训练光子传播MLP模型
    """
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
    
    # 创建数据加载器
    dataset = TensorDataset(vertex_positions, pmt_features, pe_targets, time_targets)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    
    for epoch in tqdm(range(epochs), desc="Training PhotonPropagationMLP"):
        total_loss = 0
        total_intensity_loss = 0
        total_time_loss = 0
        num_batches = 0
        
        for batch_vertex, batch_pmt_features, batch_pe_targets, batch_time_targets in dataloader:
            batch_vertex = batch_vertex.to(device)
            batch_pmt_features = batch_pmt_features.to(device)
            batch_pe_targets = batch_pe_targets.to(device)
            batch_time_targets = batch_time_targets.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            pred_intensity, pred_time = model(batch_vertex, batch_pmt_features)
            
            # 计算损失
            intensity_loss = nn.MSELoss()(pred_intensity, batch_pe_targets)
            time_loss = nn.MSELoss()(pred_time, batch_time_targets)
            
            # 组合损失：强度损失 + 时间损失
            loss = intensity_loss + 0.5 * time_loss
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_intensity_loss += intensity_loss.item()
            total_time_loss += time_loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_intensity_loss = total_intensity_loss / num_batches
        avg_time_loss = total_time_loss / num_batches
        
        scheduler.step(avg_loss)
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Total Loss = {avg_loss:.6f}, "
                  f"Intensity Loss = {avg_intensity_loss:.6f}, "
                  f"Time Loss = {avg_time_loss:.6f}")
    
    return model

def main():
    parser = argparse.ArgumentParser(description="Train PhotonPropagationMLP model")
    parser.add_argument("-i", dest="ipt", nargs="+", type=str, help="input parquet files [s.pq, t.pq]")
    parser.add_argument("-o", dest="opt", type=str, help="output pkl file")
    parser.add_argument("-g", dest="geo", type=str, help="geometry file", default="geo.h5")
    parser.add_argument("--epochs", type=int, default=100, help="training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="hidden size")
    parser.add_argument("--layers", type=int, default=4, help="number of layers")
    parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载PMT几何信息
    print("Loading PMT geometry...")
    pmt_coords, pmt_angles, channel_ids = load_pmt_geometry(args.geo)
    num_pmts = len(pmt_coords)
    print(f"Loaded {num_pmts} PMTs")
    
    # 读取训练数据
    print("Loading training data...")
    table_s = pq.read_table(args.ipt[0])  # 空间数据
    table_t = pq.read_table(args.ipt[1])  # 时间数据
    
    # 创建训练数据（符合物理逻辑）
    print("Creating training data with correct input/output logic...")
    vertex_positions, pmt_features, pe_targets, time_targets = create_training_data(
        table_s, table_t, pmt_coords, pmt_angles, channel_ids
    )
    
    # 创建模型
    print("Creating PhotonPropagationMLP model...")
    model = PhotonPropagationMLP(
        num_pmts=num_pmts,
        hidden_size=args.hidden,
        num_layers=args.layers
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练模型
    print("Training model...")
    model = train_mlp_model(
        model, vertex_positions, pmt_features, pe_targets, time_targets,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size
    )
    
    # 保存模型
    model_state = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'num_pmts': num_pmts,
            'hidden_size': args.hidden,
            'num_layers': args.layers,
        },
        'pmt_coords': pmt_coords,
        'pmt_angles': pmt_angles,
        'channel_ids': channel_ids,
        'device': str(device)
    }
    
    with open(args.opt, "wb") as fout:
        pickle.dump(model_state, fout)
    
    print(f"PhotonPropagationMLP model saved to {args.opt}")
    print("\n=== Model Architecture Summary ===")
    print(f"Input: Vertex position (x,y,z) + PMT features (x,y,z,theta,phi) for {num_pmts} PMTs")
    print(f"Output: PE intensity + time for each of {num_pmts} PMTs")
    print("Physical logic: x (vertex + PMT info) --[f=MLP]--> y (PMT responses)")

if __name__ == "__main__":
    main()
