import argparse
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
from tqdm import tqdm

class ProbeMLP(nn.Module):
    def __init__(self, hidden_size=128, num_layers=3):
        super().__init__()
        layers = []
        layers.append(nn.Linear(3, hidden_size))
        layers.append(nn.ReLU())
        
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
        
        layers.append(nn.Linear(hidden_size, 1))
        layers.append(nn.Softplus())  # 保证输出非负
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, r_theta_t):
        return self.net(r_theta_t).squeeze(-1)

def create_training_data(table_s, table_t, T=1000.0, neg_sample_ratio=2.0):
    """
    从parquet数据构造训练样本
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 处理空间数据 - 用于积分项
    x_s = table_s["x"].to_numpy()
    y_s = table_s["y"].to_numpy() 
    nEV_s = table_s["nEV"].to_numpy()
    nPE_s = table_s["nPE"].to_numpy()
    
    # 处理时间数据 - 用于正样本
    x_t = table_t["x"].to_numpy()
    y_t = table_t["y"].to_numpy()
    t_t = table_t["t"].to_numpy()
    nEV_t = table_t["nEV"].to_numpy()
    nPE_t = table_t["nPE"].to_numpy()
    
    # 构造正样本：(r, θ, t) -> nPE (实际观测到的PE数)
    pos_samples = []
    pos_weights = []
    
    for i in range(len(x_t)):
        if nPE_t[i] > 0:  # 只考虑有PE的样本
            # 根据PE数量重复采样，模拟泊松过程
            num_repeats = int(nPE_t[i])
            for _ in range(num_repeats):
                pos_samples.append([x_t[i], y_t[i], t_t[i]])
                pos_weights.append(1.0)
    
    # 构造负样本：随机时间点
    neg_samples = []
    neg_weights = []
    
    unique_spatial = np.unique(np.column_stack([x_s, y_s]), axis=0)
    num_neg = int(len(pos_samples) * neg_sample_ratio)
    
    for _ in range(num_neg):
        # 随机选择空间位置
        idx = np.random.randint(0, len(unique_spatial))
        r, theta = unique_spatial[idx]
        # 随机选择时间
        t = np.random.uniform(0, T)
        neg_samples.append([r, theta, t])
        neg_weights.append(1.0)
    
    # 构造积分用的(r,θ)对
    r_theta_pairs = []
    for i in range(len(x_s)):
        if nEV_s[i] > 0:  # 只考虑有事件的空间bin
            r_theta_pairs.append([x_s[i], y_s[i]])
    
    pos_samples = torch.tensor(pos_samples, dtype=torch.float32).to(device)
    pos_weights = torch.tensor(pos_weights, dtype=torch.float32).to(device)
    neg_samples = torch.tensor(neg_samples, dtype=torch.float32).to(device)
    neg_weights = torch.tensor(neg_weights, dtype=torch.float32).to(device)
    r_theta_pairs = torch.tensor(r_theta_pairs, dtype=torch.float32).to(device)
    
    return pos_samples, pos_weights, neg_samples, neg_weights, r_theta_pairs

def log_likelihood_loss(model, pos_samples, pos_weights, neg_samples, neg_weights, 
                       r_theta_pairs, T=1000.0, num_integral_samples=50):
    """
    计算负对数似然损失
    """
    device = pos_samples.device
    
    # 正样本项：log R(r,θ,t_j)
    if len(pos_samples) > 0:
        R_pos = model(pos_samples)
        log_R_pos = torch.log(R_pos + 1e-9)
        pos_term = (log_R_pos * pos_weights).sum()
    else:
        pos_term = 0.0
    
    # 负样本项：惩罚在随机时间点的高预测
    if len(neg_samples) > 0:
        R_neg = model(neg_samples)
        neg_term = (R_neg * neg_weights).sum() * 0.1  # 较小权重
    else:
        neg_term = 0.0
    
    # 积分项：∫R(r,θ,t)dt
    if len(r_theta_pairs) > 0:
        t_vals = torch.linspace(0, T, num_integral_samples, device=device)
        integral_term = 0.0
        
        for r_theta in r_theta_pairs:
            # 对每个(r,θ)对，在时间轴上采样
            r_theta_expanded = r_theta.unsqueeze(0).repeat(num_integral_samples, 1)
            t_expanded = t_vals.unsqueeze(1)
            rθt = torch.cat([r_theta_expanded, t_expanded], dim=1)
            
            R_vals = model(rθt)
            integral_term += R_vals.mean() * T  # 近似积分
    else:
        integral_term = 0.0
    
    # 负对数似然
    loss = -(pos_term - integral_term - neg_term)
    
    return loss, pos_term, integral_term, neg_term

def train_model(model, pos_samples, pos_weights, neg_samples, neg_weights, 
                r_theta_pairs, epochs=100, lr=1e-3, batch_size=1024):
    """
    训练MLP模型
    """
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    model.train()
    for epoch in tqdm(range(epochs), desc="Training"):
        # 随机采样batch
        if len(pos_samples) > batch_size:
            indices = torch.randperm(len(pos_samples), device=device)[:batch_size]
            pos_batch = pos_samples[indices]
            pos_w_batch = pos_weights[indices]
        else:
            pos_batch = pos_samples
            pos_w_batch = pos_weights
            
        if len(neg_samples) > batch_size:
            indices = torch.randperm(len(neg_samples), device=device)[:batch_size]
            neg_batch = neg_samples[indices]
            neg_w_batch = neg_weights[indices]
        else:
            neg_batch = neg_samples
            neg_w_batch = neg_weights
        
        # 计算损失
        loss, pos_term, integral_term, neg_term = log_likelihood_loss(
            model, pos_batch, pos_w_batch, neg_batch, neg_w_batch, r_theta_pairs
        )
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        scheduler.step(loss)
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Loss={loss:.4f}, Pos={pos_term:.4f}, "
                  f"Integral={integral_term:.4f}, Neg={neg_term:.4f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", dest="ipt", nargs="+", type=str, help="input parquet files")
    parser.add_argument("-o", dest="opt", type=str, help="output pkl file")
    parser.add_argument("--epochs", type=int, default=200, help="training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--hidden", type=int, default=128, help="hidden layer size")
    parser.add_argument("--layers", type=int, default=3, help="number of layers")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 读取数据
    print("Loading data...")
    table_s = pq.read_table(args.ipt[0])
    table_t = pq.read_table(args.ipt[1])
    
    # 创建训练数据
    print("Creating training data...")
    pos_samples, pos_weights, neg_samples, neg_weights, r_theta_pairs = create_training_data(
        table_s, table_t
    )
    
    print(f"Positive samples: {len(pos_samples)}")
    print(f"Negative samples: {len(neg_samples)}")
    print(f"Spatial pairs: {len(r_theta_pairs)}")
    
    # 数据归一化
    all_samples = torch.cat([pos_samples, neg_samples], dim=0)
    mean = all_samples.mean(dim=0)
    std = all_samples.std(dim=0)
    
    pos_samples = (pos_samples - mean) / (std + 1e-8)
    neg_samples = (neg_samples - mean) / (std + 1e-8)
    r_theta_pairs_norm = (torch.cat([r_theta_pairs, torch.zeros(len(r_theta_pairs), 1, device=device)], dim=1) - mean) / (std + 1e-8)
    r_theta_pairs_norm = r_theta_pairs_norm[:, :2]  # 只保留r,θ
    
    # 创建并训练模型
    print("Creating model...")
    model = ProbeMLP(hidden_size=args.hidden, num_layers=args.layers).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    print("Training model...")
    train_model(model, pos_samples, pos_weights, neg_samples, neg_weights, 
                r_theta_pairs_norm, epochs=args.epochs, lr=args.lr)
    
    # 获取时间bin信息
    t_bins = np.unique(table_t["t"].to_numpy())
    t_binwidth = t_bins[1] - t_bins[0] if len(t_bins) > 1 else 1.0
    
    # 保存模型和归一化参数
    model.eval()
    model_state = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'hidden_size': args.hidden,
            'num_layers': args.layers
        },
        'normalization': {
            'mean': mean.cpu().numpy(),
            'std': std.cpu().numpy()
        },
        't_binwidth': t_binwidth
    }
    
    with open(args.opt, "wb") as fout:
        pickle.dump(model_state, fout)
    
    print(f"Model saved to {args.opt}")

if __name__ == "__main__":
    main()
