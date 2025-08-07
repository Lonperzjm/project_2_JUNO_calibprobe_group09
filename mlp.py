import argparse
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
from tqdm import tqdm

class PhotonPropagationMLP(nn.Module):
    """
    光子传播MLP模型 - 与GAM/GBM接口对齐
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
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 空间网络：(x, y, log_nEV) -> PE
        self.spatial_net = self._build_network(3, hidden_size, num_layers, dropout)
        
        # 时间网络：(x, y, t, log_nEV) -> PE  
        self.temporal_net = self._build_network(4, hidden_size, num_layers, dropout)
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _build_network(self, input_dim, hidden_size, num_layers, dropout):
        """构建网络"""
        layers = []
        
        # 输入层
        layers.append(nn.Linear(input_dim, hidden_size))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # 隐藏层
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        # 输出层
        layers.append(nn.Linear(hidden_size, 1))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self, m):
        """权重初始化"""
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, a=np.sqrt(5))
            if m.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                nn.init.uniform_(m.bias, -1 / np.sqrt(fan_in), 1 / np.sqrt(fan_in))
    
    def predict_spatial(self, X):
        """
        空间预测：(x, y, log_nEV) -> PE
        
        Args:
            X: [N, 3] 输入特征 [x, y, log_nEV]
        
        Returns:
            predictions: [N] PE预测
        """
        self.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            if next(self.parameters()).is_cuda:
                X_tensor = X_tensor.cuda()
            
            output = self.spatial_net(X_tensor)
            return torch.relu(output).squeeze(-1)  # 确保非负
    
    def predict_temporal(self, X):
        """
        时间预测：(x, y, t, log_nEV) -> PE
        
        Args:
            X: [N, 4] 输入特征 [x, y, t, log_nEV]
        
        Returns:
            predictions: [N] PE预测
        """
        self.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            if next(self.parameters()).is_cuda:
                X_tensor = X_tensor.cuda()
            
            output = self.temporal_net(X_tensor)
            return torch.relu(output).squeeze(-1)  # 确保非负
    
    def get_config(self):
        """获取模型配置"""
        return {
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
        }

class MLPWrapper:
    """与GBM兼容的模型包装器"""
    
    def __init__(self, model, is_spatial=True):
        self.model = model
        self.is_spatial = is_spatial
        # 将模型移到CPU以便序列化
        self.model.cpu()
    
    def predict(self, X):
        """预测接口，与GBM兼容"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            
            if self.is_spatial:
                # 空间预测
                output = self.model.spatial_net(X_tensor)
            else:
                # 时间预测
                output = self.model.temporal_net(X_tensor)
            
            predictions = torch.relu(output).squeeze(-1)
            return predictions.numpy()

def create_training_data(table_s, table_t):
    """
    创建与GAM/GBM一致的训练数据
    
    Args:
        table_s: 空间数据表
        table_t: 时间数据表
    
    Returns:
        X_s, y_s, X_t, y_t: 训练数据
    """
    print("创建空间训练数据...")
    
    # 空间数据
    x_s = table_s["x"].to_numpy()
    y_s = table_s["y"].to_numpy()
    nEV_s = table_s["nEV"].to_numpy()
    nPE_s = table_s["nPE"].to_numpy()
    
    log_nEV_s = np.log(nEV_s + 1e-8)
    X_s = np.stack([x_s, y_s, log_nEV_s], axis=1).astype(np.float32)
    y_s = nPE_s.astype(np.float32)
    
    print(f"空间数据: {len(X_s)} 样本")
    print(f"nPE范围: [{y_s.min():.3f}, {y_s.max():.3f}]")
    
    print("创建时间训练数据...")
    
    # 时间数据
    x_t = table_t["x"].to_numpy()
    y_t = table_t["y"].to_numpy()
    t_t = table_t["t"].to_numpy()
    nEV_t = table_t["nEV"].to_numpy()
    nPE_t = table_t["nPE"].to_numpy()
    
    # 过滤异常值
    valid_mask = (nEV_t > 0) & (nPE_t >= 0) & (t_t >= 0) & (t_t <= 1000)
    
    log_nEV_t = np.log(nEV_t[valid_mask] + 1e-8)
    X_t = np.stack([
        x_t[valid_mask], 
        y_t[valid_mask], 
        t_t[valid_mask], 
        log_nEV_t
    ], axis=1).astype(np.float32)
    y_t = nPE_t[valid_mask].astype(np.float32)
    
    print(f"时间数据: {len(X_t)} 样本")
    print(f"时间范围: [{X_t[:, 2].min():.1f}, {X_t[:, 2].max():.1f}] ns")
    
    return X_s, y_s, X_t, y_t

def poisson_loss(predictions, targets):
    """泊松损失函数"""
    predictions = torch.clamp(predictions, min=1e-8, max=1e8)
    nll = predictions - targets * torch.log(predictions)
    return torch.mean(nll)

def train_model(model, X_s, y_s, X_t, y_t, epochs=100, lr=1e-3, batch_size=64):
    """
    训练MLP模型
    
    Args:
        model: PhotonPropagationMLP模型
        X_s, y_s: 空间训练数据
        X_t, y_t: 时间训练数据
        epochs: 训练轮数
        lr: 学习率
        batch_size: 批大小
    
    Returns:
        trained_model: 训练好的模型
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 数据加载器
    spatial_dataset = TensorDataset(
        torch.tensor(X_s, dtype=torch.float32),
        torch.tensor(y_s, dtype=torch.float32)
    )
    temporal_dataset = TensorDataset(
        torch.tensor(X_t, dtype=torch.float32),
        torch.tensor(y_t, dtype=torch.float32)
    )
    
    spatial_loader = DataLoader(spatial_dataset, batch_size=batch_size, shuffle=True)
    temporal_loader = DataLoader(temporal_dataset, batch_size=batch_size, shuffle=True)
    
    model.train()
    best_loss = float('inf')
    
    for epoch in tqdm(range(epochs), desc="Training MLP"):
        total_loss = 0
        num_batches = 0
        
        # 训练空间网络
        for batch_X, batch_y in spatial_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            predictions = model.spatial_net(batch_X).squeeze(-1)
            predictions = torch.relu(predictions)  # 确保非负
            loss = poisson_loss(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        # 训练时间网络
        for batch_X, batch_y in temporal_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            predictions = model.temporal_net(batch_X).squeeze(-1)
            predictions = torch.relu(predictions)  # 确保非负
            loss = poisson_loss(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        scheduler.step()
        
        if avg_loss < best_loss:
            best_loss = avg_loss
        
        if epoch % 20 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch}: Loss = {avg_loss:.6f}, LR = {current_lr:.2e}")
    
    return model

def main():
    parser = argparse.ArgumentParser(description="Train PhotonPropagationMLP")
    parser.add_argument("-i", dest="ipt", nargs="+", type=str, help="input parquet files [s.pq, t.pq]")
    parser.add_argument("-o", dest="opt", type=str, help="output pkl file")
    parser.add_argument("--epochs", type=int, default=100, help="training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="hidden size")
    parser.add_argument("--layers", type=int, default=4, help="number of layers")
    parser.add_argument("--batch-size", type=int, default=64, help="batch size")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 读取训练数据
    print("Loading training data...")
    table_s = pq.read_table(args.ipt[0])  # 空间数据
    table_t = pq.read_table(args.ipt[1])  # 时间数据
    
    # 创建训练数据
    X_s, y_s, X_t, y_t = create_training_data(table_s, table_t)
    
    # 计算时间bin宽度（与GBM保持一致）
    t_bins = np.unique(table_t["t"].to_numpy())
    t_binwidth = t_bins[1] - t_bins[0] if len(t_bins) > 1 else 1.0
    
    # 创建模型
    print("Creating MLP model...")
    model = PhotonPropagationMLP(
        hidden_size=args.hidden,
        num_layers=args.layers
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练模型
    print("Training model...")
    model = train_model(
        model, X_s, y_s, X_t, y_t,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size
    )
    
    # 保存前先将模型移到CPU
    model.cpu()
    
    # 保存模型（与GBM格式兼容）
    model_s = MLPWrapper(model, is_spatial=True)
    model_t = MLPWrapper(model, is_spatial=False)
    
    models = {
        "model_s": model_s,
        "model_t": model_t,
        "t_binwidth": t_binwidth,
        # 额外的MLP特定信息
        "mlp_state_dict": model.state_dict(),
        "mlp_config": model.get_config(),
    }
    
    print(f"Saving model to {args.opt}...")
    import os
    os.makedirs(os.path.dirname(args.opt), exist_ok=True)
    
    with open(args.opt, "wb") as fout:
        pickle.dump(models, fout)
    
    print(f"MLP model saved to {args.opt}")
    print("\n=== Model Summary ===")
    print(f"Hidden size: {args.hidden}")
    print(f"Layers: {args.layers}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Interface: Compatible with GAM/GBM")

if __name__ == "__main__":
    main()