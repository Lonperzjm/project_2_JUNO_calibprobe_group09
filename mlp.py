import argparse
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import h5py
import pickle
from sklearn.model_selection import train_test_split
from tqdm import tqdm

class PhotonPropagationMLP(nn.Module):
    """
    光子传播MLP模型 - 简化版，去除nEV参数
    """
    
    def __init__(self, hidden_size=128, num_layers=3, dropout=0.1):
        """
        初始化MLP模型
        
        Args:
            hidden_size: int, 隐藏层维度
            num_layers: int, 隐藏层数量
            dropout: float, dropout比率
        """
        super(PhotonPropagationMLP, self).__init__()
        
        # 空间网络：(x, y) -> PE （去除log_nEV）
        spatial_layers = [nn.Linear(2, hidden_size), nn.Softplus()]
        
        # 时间网络：(x, y, t) -> PE （去除log_nEV）
        temporal_layers = [nn.Linear(3, hidden_size), nn.Softplus()]
        
        # 添加隐藏层
        for _ in range(num_layers - 1):
            spatial_layers.extend([
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.Softplus()
            ])
            temporal_layers.extend([
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.Softplus()
            ])
        
        # 输出层（使用Softplus确保非负输出）
        spatial_layers.extend([nn.Dropout(dropout), nn.Linear(hidden_size, 1), nn.Softplus()])
        temporal_layers.extend([nn.Dropout(dropout), nn.Linear(hidden_size, 1), nn.Softplus()])
        
        self.spatial_net = nn.Sequential(*spatial_layers)
        self.temporal_net = nn.Sequential(*temporal_layers)
        
        # 初始化权重
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Xavier初始化"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)
    
    def forward(self, X_s, X_t):
        """
        前向传播
        
        Args:
            X_s: [N, 2] 空间特征 (x, y)
            X_t: [M, 3] 时间特征 (x, y, t)
        
        Returns:
            pred_s: [N] 空间预测
            pred_t: [M] 时间预测
        """
        pred_s = self.spatial_net(X_s).squeeze(-1)
        pred_t = self.temporal_net(X_t).squeeze(-1)
        return pred_s, pred_t
    
    def predict_spatial(self, X):
        """
        空间预测：(x, y) -> PE
        
        Args:
            X: [N, 2] 输入特征 [x, y]
        
        Returns:
            predictions: [N] PE预测
        """
        self.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.tensor(X, dtype=torch.float32)
            X = X.to(next(self.parameters()).device)
            pred = self.spatial_net(X).squeeze(-1)
            return pred.cpu().numpy()
    
    def predict_temporal(self, X):
        """
        时间预测：(x, y, t) -> LC
        
        Args:
            X: [N, 3] 输入特征 [x, y, t]
        
        Returns:
            predictions: [N] LC预测
        """
        self.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.tensor(X, dtype=torch.float32)
            X = X.to(next(self.parameters()).device)
            pred = self.temporal_net(X).squeeze(-1)
            return pred.cpu().numpy()

class MLPWrapper:
    """
    MLP模型包装器，提供sklearn-like接口
    """
    
    def __init__(self, model):
        self.model = model
        
    def predict(self, X):
        """
        预测接口
        
        Args:
            X: 输入特征
        
        Returns:
            predictions: 预测结果
        """
        # 根据输入维度判断使用哪个网络
        if X.shape[1] == 2:
            return self.model.predict_spatial(X)
        elif X.shape[1] == 3:
            return self.model.predict_temporal(X)
        else:
            raise ValueError(f"Unexpected input dimension: {X.shape[1]}")

def poisson_loss(y_pred, y_true):
    """
    Poisson损失函数
    """
    return torch.mean(y_pred - y_true * torch.log(y_pred + 1e-8))

def train_model(X_s, y_s, X_t, y_t, 
                epochs=100, 
                batch_size=256, 
                lr=0.001,
                hidden_size=128,
                num_layers=3,
                dropout=0.1,
                device='auto',
                val_split=0.2):
    """
    训练MLP模型
    
    Args:
        X_s, y_s: 空间训练数据
        X_t, y_t: 时间训练数据
        epochs: 训练轮数
        batch_size: 批大小
        lr: 学习率
        hidden_size: 隐藏层维度
        num_layers: 隐藏层数量
        dropout: dropout比率
        device: 设备('auto', 'cpu', 'cuda')
        val_split: 验证集比例
    
    Returns:
        model: 训练好的模型
        history: 训练历史
    """
    # 设备设置
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    print(f"使用设备: {device}")
    
    # 数据分割
    X_s_train, X_s_val, y_s_train, y_s_val = train_test_split(
        X_s, y_s, test_size=val_split, random_state=42
    )
    X_t_train, X_t_val, y_t_train, y_t_val = train_test_split(
        X_t, y_t, test_size=val_split, random_state=42
    )
    
    print(f"训练数据 - 空间: {len(X_s_train)}, 时间: {len(X_t_train)}")
    print(f"验证数据 - 空间: {len(X_s_val)}, 时间: {len(X_t_val)}")
    
    # 转换为PyTorch张量
    X_s_train = torch.tensor(X_s_train, dtype=torch.float32)
    y_s_train = torch.tensor(y_s_train, dtype=torch.float32)
    X_t_train = torch.tensor(X_t_train, dtype=torch.float32)
    y_t_train = torch.tensor(y_t_train, dtype=torch.float32)
    
    X_s_val = torch.tensor(X_s_val, dtype=torch.float32)
    y_s_val = torch.tensor(y_s_val, dtype=torch.float32)
    X_t_val = torch.tensor(X_t_val, dtype=torch.float32)
    y_t_val = torch.tensor(y_t_val, dtype=torch.float32)
    
    # 创建数据加载器
    spatial_dataset = TensorDataset(X_s_train, y_s_train)
    temporal_dataset = TensorDataset(X_t_train, y_t_train)
    
    spatial_loader = DataLoader(spatial_dataset, batch_size=batch_size, shuffle=True)
    temporal_loader = DataLoader(temporal_dataset, batch_size=batch_size, shuffle=True)
    
    # 创建模型
    model = PhotonPropagationMLP(
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    # 训练历史
    history = {
        'train_loss_s': [], 'train_loss_t': [],
        'val_loss_s': [], 'val_loss_t': []
    }
    
    print(f"\n开始训练，epochs={epochs}, batch_size={batch_size}, lr={lr}")
    print(f"模型参数: hidden_size={hidden_size}, num_layers={num_layers}, dropout={dropout}")
    
    for epoch in range(epochs):
        model.train()
        
        # 训练空间网络
        train_loss_s = 0.0
        for batch_X, batch_y in spatial_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            pred_s = model.spatial_net(batch_X).squeeze(-1)
            loss = poisson_loss(pred_s, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss_s += loss.item()
        
        # 训练时间网络
        train_loss_t = 0.0
        for batch_X, batch_y in temporal_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            pred_t = model.temporal_net(batch_X).squeeze(-1)
            loss = poisson_loss(pred_t, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss_t += loss.item()
        
        # 验证
        model.eval()
        with torch.no_grad():
            X_s_val_device = X_s_val.to(device)
            y_s_val_device = y_s_val.to(device)
            X_t_val_device = X_t_val.to(device)
            y_t_val_device = y_t_val.to(device)
            
            val_pred_s = model.spatial_net(X_s_val_device).squeeze(-1)
            val_pred_t = model.temporal_net(X_t_val_device).squeeze(-1)
            
            val_loss_s = poisson_loss(val_pred_s, y_s_val_device).item()
            val_loss_t = poisson_loss(val_pred_t, y_t_val_device).item()
        
        # 记录历史
        train_loss_s /= len(spatial_loader)
        train_loss_t /= len(temporal_loader)
        
        history['train_loss_s'].append(train_loss_s)
        history['train_loss_t'].append(train_loss_t)
        history['val_loss_s'].append(val_loss_s)
        history['val_loss_t'].append(val_loss_t)
        
        # 学习率调度
        total_val_loss = val_loss_s + val_loss_t
        scheduler.step(total_val_loss)
        
        # 打印进度
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"  Train Loss - Spatial: {train_loss_s:.4f}, Temporal: {train_loss_t:.4f}")
            print(f"  Val Loss - Spatial: {val_loss_s:.4f}, Temporal: {val_loss_t:.4f}")
            print(f"  Total Val Loss: {total_val_loss:.4f}")
    
    print("训练完成!")
    return model, history

def create_training_data(table_s, table_t):
    """
    创建与GAM/GBM一致的训练数据，去除nEV参数，添加特征归一化
    
    Args:
        table_s: 空间数据表
        table_t: 时间数据表
    
    Returns:
        X_s, y_s, X_t, y_t: 训练数据
        normalization_params: 归一化参数（用于预测时反归一化）
    """
    from config import R0  # 导入液闪区域半径
    
    print("创建空间训练数据...")
    
    # 空间数据 - 去除nEV
    x_s = table_s["x"].to_numpy()
    y_s = table_s["y"].to_numpy()
    nPE_s = table_s["nPE"].to_numpy()
    
    # 特征归一化：将坐标归一化到 [-1, 1] 范围
    # 使用物理边界 R0 = 17700 mm 作为归一化因子
    x_s_norm = x_s / R0
    y_s_norm = y_s / R0
    
    X_s = np.stack([x_s_norm, y_s_norm], axis=1).astype(np.float32)
    y_s = nPE_s.astype(np.float32)
    
    print(f"空间数据: {len(X_s)} 样本")
    print(f"nPE范围: [{y_s.min():.3f}, {y_s.max():.3f}]")
    print(f"x_norm范围: [{x_s_norm.min():.3f}, {x_s_norm.max():.3f}]")
    print(f"y_norm范围: [{y_s_norm.min():.3f}, {y_s_norm.max():.3f}]")
    
    print("创建时间训练数据...")
    
    # 时间数据 - 去除nEV
    x_t = table_t["x"].to_numpy()
    y_t = table_t["y"].to_numpy()
    t_t = table_t["t"].to_numpy()
    nPE_t = table_t["nPE"].to_numpy()
    
    # 过滤异常值 - 不再需要nEV检查
    valid_mask = (nPE_t >= 0) & (t_t >= 0) & (t_t <= 1000)
    
    # 特征归一化
    x_t_norm = x_t[valid_mask] / R0
    y_t_norm = y_t[valid_mask] / R0
    t_t_norm = t_t[valid_mask] / 1000.0  # 时间归一化到 [0, 1]
    
    X_t = np.stack([
        x_t_norm, 
        y_t_norm, 
        t_t_norm
    ], axis=1).astype(np.float32)
    y_t = nPE_t[valid_mask].astype(np.float32)
    
    print(f"时间数据: {len(X_t)} 样本")
    print(f"时间归一化范围: [{X_t[:, 2].min():.3f}, {X_t[:, 2].max():.3f}]")
    
    # 归一化参数，用于保存和预测时使用
    normalization_params = {
        'spatial_scale': R0,
        'temporal_scale': 1000.0
    }
    
    return X_s, y_s, X_t, y_t, normalization_params

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='MLP训练')
    
    # 兼容旧版本的参数格式
    parser.add_argument('-i', dest='ipt', nargs='+', type=str, help='输入parquet文件 [s.pq, t.pq]')
    parser.add_argument('-o', dest='opt', type=str, help='输出pkl文件')
    
    # 也支持新版本的参数格式
    parser.add_argument('--s', type=str, help='空间数据文件路径')
    parser.add_argument('--t', type=str, help='时间数据文件路径')
    parser.add_argument('--output', type=str, help='输出模型路径')
    
    # 训练参数 - 保持与旧版本兼容
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--hidden', type=int, default=256, help='隐藏层维度')
    parser.add_argument('--layers', type=int, default=4, help='隐藏层数量')
    parser.add_argument('--batch-size', type=int, default=256, help='批大小')
    parser.add_argument('--validation-split', type=float, default=0.1, help='验证集比例')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout比率')
    parser.add_argument('--device', default='auto', help='设备选择')
    
    args = parser.parse_args()
    
    # 处理输入文件参数的兼容性
    if args.ipt:
        s_file, t_file = args.ipt[0], args.ipt[1]
        output_file = args.opt
    else:
        # 使用新格式参数
        s_file = args.s
        t_file = args.t
        output_file = args.output
    
    # 检查必要参数
    if not s_file or not t_file or not output_file:
        parser.error("必须提供输入文件和输出文件路径")
    
    # 加载数据
    print("加载数据...")
    table_s = pq.read_table(s_file).to_pandas()
    table_t = pq.read_table(t_file).to_pandas()
    
    # 创建训练数据
    X_s, y_s, X_t, y_t, normalization_params = create_training_data(table_s, table_t)
    
    # 训练模型 - 使用兼容的参数名
    model, history = train_model(
        X_s, y_s, X_t, y_t,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_size=args.hidden,  # 使用旧版本参数名
        num_layers=args.layers,   # 使用旧版本参数名
        dropout=args.dropout,
        device=args.device,
        val_split=args.validation_split  # 使用旧版本参数名
    )
    
    # 创建包装器
    wrapper_s = MLPWrapper(model)
    wrapper_t = MLPWrapper(model)
    
    # 保存模型
    print(f"保存模型到 {output_file}")
    save_data = {
        "model_s": wrapper_s,
        "model_t": wrapper_t,
        "t_binwidth": 1.0,  # 与GAM/GBM保持一致
        "mlp_state_dict": model.state_dict(),
        "mlp_config": {
            "hidden_size": args.hidden,
            "num_layers": args.layers,
            "dropout": args.dropout
        },
        "normalization_params": normalization_params,  # 保存归一化参数
        "history": history
    }
    
    with open(output_file, "wb") as f:
        pickle.dump(save_data, f)
    
    print("训练完成!")

if __name__ == "__main__":
    main()
