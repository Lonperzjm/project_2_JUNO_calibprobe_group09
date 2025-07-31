"""
MLP probe函数接口
用于与draw.py兼容
"""
import numpy as np
import torch
import torch.nn as nn
import pickle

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
        layers.append(nn.Softplus())
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, r_theta_t):
        return self.net(r_theta_t).squeeze(-1)

class MLPProbe:
    def __init__(self, model_path):
        """加载MLP模型"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)
        
        # 重建模型
        config = model_data['model_config']
        self.model = ProbeMLP(
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers']
        ).to(self.device)
        
        # 加载权重
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.eval()
        
        # 加载归一化参数
        self.mean = torch.tensor(model_data['normalization']['mean'], device=self.device)
        self.std = torch.tensor(model_data['normalization']['std'], device=self.device)
        self.t_binwidth = model_data['t_binwidth']
    
    def normalize_input(self, r, theta, t):
        """归一化输入"""
        inputs = torch.tensor([r, theta, t], dtype=torch.float32, device=self.device)
        return (inputs - self.mean) / (self.std + 1e-8)
    
    def probe_s(self, x, y):
        """空间probe函数 λ(r,θ) = ∫R(r,θ,t)dt"""
        r, theta = x, y
        
        # 在时间轴上积分
        t_vals = np.linspace(0, 1000, 100)  # 0-1000ns，100个采样点
        total = 0.0
        
        with torch.no_grad():
            for t in t_vals:
                inputs = self.normalize_input(r, theta, t).unsqueeze(0)
                R_val = self.model(inputs).item()
                total += R_val
        
        # 近似积分：平均值 × 积分区间
        lambda_val = total / len(t_vals) * 1000
        return lambda_val
    
    def probe_t(self, x, y, t):
        """时间probe函数 R(r,θ,t)"""
        r, theta = x, y
        
        with torch.no_grad():
            inputs = self.normalize_input(r, theta, t).unsqueeze(0)
            R_val = self.model(inputs).item()
        
        return R_val

def load_mlp_model(model_path):
    """工厂函数，用于draw.py调用"""
    return MLPProbe(model_path)
