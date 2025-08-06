import pickle
import numpy as np
import torch
import h5py
from coefficient import ProbeBase
from config import *

class Probe(ProbeBase):
    """
    MLP模型的Probe类，实现coefficient.ProbeBase接口
    """
    def __init__(self, model_file):
        self.model_file = model_file
        self.model, self.model_state = self.load_mlp_model(model_file)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        # 获取PMT几何信息
        self.pmt_coords = self.model_state['pmt_coords']
        self.pmt_angles = self.model_state['pmt_angles']
        
    def load_mlp_model(self, model_file):
        """加载MLP模型"""
        with open(model_file, "rb") as f:
            model_state = pickle.load(f)
        
        from mlp import PhotonPropagationMLP
        
        config = model_state['model_config']
        model = PhotonPropagationMLP(
            num_pmts=config['num_pmts'],
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers']
        )
        
        model.load_state_dict(model_state['model_state_dict'])
        model.eval()
        
        return model, model_state
    
    def get_mu(self, rs, thetas, batch_limit=64):
        """
        计算λ(r,θ) = ∫R(r,θ,t)dt
        对应coefficient.ProbeBase.get_mu方法
        使用分批处理避免OOM
        """
        # 处理theta范围
        thetas_adj = thetas.copy()
        thetas_adj[thetas_adj > np.pi] = 2*np.pi - thetas_adj[thetas_adj > np.pi]
        
        shape = rs.shape
        rs_flat = rs.flatten()
        thetas_flat = thetas_adj.flatten()
        
        print(f"DEBUG: get_mu 分批处理 {len(rs_flat)} 个点，批大小: {batch_limit}")
        
        results = []
        for start in range(0, len(rs_flat), batch_limit):
            end = min(start + batch_limit, len(rs_flat))
            batch_rs = rs_flat[start:end]
            batch_thetas = thetas_flat[start:end]
            print(f"  处理批次 {start//batch_limit + 1}/{(len(rs_flat) + batch_limit - 1)//batch_limit}: {len(batch_rs)} 个点")
            batch_results = self._batch_lambda_MLP(batch_rs, batch_thetas)
            results.append(batch_results)
        
        return (np.concatenate(results) / FACTOR).reshape(shape)
    
    def get_lc(self, rs, thetas, ts, batch_limit=64):
        """
        计算R(r,θ,t)
        对应coefficient.ProbeBase.get_lc方法
        使用分批处理避免OOM
        """
        # 处理theta范围
        thetas_adj = thetas.copy()
        thetas_adj[thetas_adj > np.pi] = 2*np.pi - thetas_adj[thetas_adj > np.pi]
        
        shape = rs.shape
        rs_flat = rs.flatten()
        thetas_flat = thetas_adj.flatten()
        ts_flat = ts.flatten()
        
        print(f"DEBUG: get_lc 分批处理 {len(rs_flat)} 个点，批大小: {batch_limit}")
        
        results = []
        for start in range(0, len(rs_flat), batch_limit):
            end = min(start + batch_limit, len(rs_flat))
            batch_rs = rs_flat[start:end]
            batch_thetas = thetas_flat[start:end]
            batch_ts = ts_flat[start:end]
            print(f"  处理批次 {start//batch_limit + 1}/{(len(rs_flat) + batch_limit - 1)//batch_limit}: {len(batch_rs)} 个点")
            batch_results = self._batch_R_MLP(batch_rs, batch_thetas, batch_ts)
            results.append(batch_results)
        
        return (np.concatenate(results) / FACTOR).reshape(shape)
    
    def _batch_lambda_MLP(self, rs, thetas):
        """批量计算lambda_MLP"""
        # 转换为笛卡尔坐标
        vertex_xs = rs * np.cos(thetas)
        vertex_ys = rs * np.sin(thetas)
        vertex_zs = np.zeros_like(rs)
        
        # 堆叠为批次
        vertex_positions = np.stack([vertex_xs, vertex_ys, vertex_zs], axis=1)  # shape: (batch, 3)
        
        # 创建PMT特征批次
        from mlp import create_pmt_features
        batch_size = len(rs)
        
        # 为每个顶点创建PMT特征
        all_pmt_features = []
        for i in range(batch_size):
            pmt_features = create_pmt_features(vertex_positions[i], self.pmt_coords, self.pmt_angles)
            all_pmt_features.append(pmt_features)
        
        # 转换为tensor
        vertex_tensor = torch.tensor(vertex_positions, dtype=torch.float32).to(self.device)
        pmt_tensor = torch.tensor(np.stack(all_pmt_features), dtype=torch.float32).to(self.device)
        
        # 批量前向传播
        with torch.no_grad():
            pe_intensity, pe_time = self.model(vertex_tensor, pmt_tensor)
        
        # 批量计算lambda值
        pe_intensity_np = pe_intensity.cpu().numpy()  # shape: (batch, num_pmts)
        pe_time_np = pe_time.cpu().numpy()  # shape: (batch, num_pmts)
        
        # 批量积分
        t_values = np.linspace(0, T_MAX, 50)
        sigma = pe_time_np * 0.1 + 1e-3  # shape: (batch, num_pmts)
        
        results = []
        for b in range(batch_size):
            # 为这个batch计算积分
            t_grid = t_values[:, np.newaxis]  # shape: (50, 1)
            pe_time_grid = pe_time_np[b][np.newaxis, :]  # shape: (1, num_pmts)
            sigma_grid = sigma[b][np.newaxis, :]  # shape: (1, num_pmts)
            
            # 计算高斯概率密度
            time_prob_grid = np.exp(-0.5 * ((t_grid - pe_time_grid) / sigma_grid) ** 2) / (sigma_grid * np.sqrt(2 * np.pi))
            
            # 计算R值并积分
            R_values = np.sum(pe_intensity_np[b][np.newaxis, :] * time_prob_grid, axis=1)
            integral = np.trapz(R_values, t_values)
            results.append(integral)
        
        return np.array(results)
    
    def _batch_R_MLP(self, rs, thetas, ts):
        """批量计算R_MLP"""
        # 转换为笛卡尔坐标
        vertex_xs = rs * np.cos(thetas)
        vertex_ys = rs * np.sin(thetas)
        vertex_zs = np.zeros_like(rs)
        
        # 堆叠为批次
        vertex_positions = np.stack([vertex_xs, vertex_ys, vertex_zs], axis=1)  # shape: (batch, 3)
        
        # 创建PMT特征批次
        from mlp import create_pmt_features
        batch_size = len(rs)
        
        # 为每个顶点创建PMT特征
        all_pmt_features = []
        for i in range(batch_size):
            pmt_features = create_pmt_features(vertex_positions[i], self.pmt_coords, self.pmt_angles)
            all_pmt_features.append(pmt_features)
        
        # 转换为tensor
        vertex_tensor = torch.tensor(vertex_positions, dtype=torch.float32).to(self.device)
        pmt_tensor = torch.tensor(np.stack(all_pmt_features), dtype=torch.float32).to(self.device)
        
        # 批量前向传播
        with torch.no_grad():
            pe_intensity, pe_time = self.model(vertex_tensor, pmt_tensor)
        
        # 批量计算R值
        pe_intensity_np = pe_intensity.cpu().numpy()  # shape: (batch, num_pmts)
        pe_time_np = pe_time.cpu().numpy()  # shape: (batch, num_pmts)
        
        # 为每个样本计算对应时间点的R值
        results = []
        for i in range(batch_size):
            t = ts[i]
            sigma = pe_time_np[i] * 0.1 + 1e-3
            time_prob = np.exp(-0.5 * ((t - pe_time_np[i]) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            R_value = np.sum(pe_intensity_np[i] * time_prob)
            results.append(R_value)
        
        return np.array(results)

    def _get_model_outputs(self, r, theta):
        """获取模型输出，只执行一次前向传播"""
        # 转换极坐标到笛卡尔坐标
        vertex_x = r * np.cos(theta)
        vertex_y = r * np.sin(theta)
        vertex_z = 0.0
        vertex_pos = np.array([vertex_x, vertex_y, vertex_z])
        
        # 创建PMT特征
        from mlp import create_pmt_features
        pmt_features = create_pmt_features(vertex_pos, self.pmt_coords, self.pmt_angles)
        
        # 转换为tensor
        vertex_tensor = torch.tensor(vertex_pos, dtype=torch.float32).unsqueeze(0).to(self.device)
        pmt_tensor = torch.tensor(pmt_features, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # 前向传播
        with torch.no_grad():
            pe_intensity, pe_time = self.model(vertex_tensor, pmt_tensor)
        
        # 返回numpy数组
        pe_intensity_np = pe_intensity.cpu().numpy()[0]
        pe_time_np = pe_time.cpu().numpy()[0]
        
        return pe_intensity_np, pe_time_np
    
    def R_MLP_batch(self, r, theta, ts):
        """批量计算多个时间点的R(r,θ,t)值"""
        # 只执行一次前向传播
        pe_intensity_np, pe_time_np = self._get_model_outputs(r, theta)
        
        # 批量计算所有时间点的R值
        sigma = pe_time_np * 0.1 + 1e-3
        
        # 向量化计算时间概率
        ts_grid = ts[:, np.newaxis]  # shape: (n_times, 1)
        pe_time_grid = pe_time_np[np.newaxis, :]  # shape: (1, num_pmts)
        sigma_grid = sigma[np.newaxis, :]  # shape: (1, num_pmts)
        
        # 批量计算高斯概率密度 shape: (n_times, num_pmts)
        time_prob_grid = np.exp(-0.5 * ((ts_grid - pe_time_grid) / sigma_grid) ** 2) / (sigma_grid * np.sqrt(2 * np.pi))
        
        # 计算每个时间点的R值 shape: (n_times,)
        R_values = np.sum(pe_intensity_np[np.newaxis, :] * time_prob_grid, axis=1)
        
        return R_values
    
    def R_MLP(self, r, theta, t):
        """计算R(r,θ,t) - 兼容性接口"""
        return self.R_MLP_batch(r, theta, np.array([t]))[0]
    
    def lambda_MLP(self, r, theta):
        """计算λ(r,θ) = ∫R(r,θ,t)dt - 优化版本，只执行一次前向传播"""
        # 只执行一次前向传播
        pe_intensity_np, pe_time_np = self._get_model_outputs(r, theta)
        
        # 批量计算所有时间点的R值
        t_values = np.linspace(0, T_MAX, 50)
        sigma = pe_time_np * 0.1 + 1e-3
        
        # 向量化计算时间概率
        t_grid = t_values[:, np.newaxis]  # shape: (50, 1)
        pe_time_grid = pe_time_np[np.newaxis, :]  # shape: (1, num_pmts)
        sigma_grid = sigma[np.newaxis, :]  # shape: (1, num_pmts)
        
        # 批量计算高斯概率密度 shape: (50, num_pmts)
        time_prob_grid = np.exp(-0.5 * ((t_grid - pe_time_grid) / sigma_grid) ** 2) / (sigma_grid * np.sqrt(2 * np.pi))
        
        # 计算每个时间点的R值 shape: (50,)
        R_values = np.sum(pe_intensity_np[np.newaxis, :] * time_prob_grid, axis=1)
        
        # 积分
        integral = np.trapz(R_values, t_values)
        return integral

# draw.py兼容性函数
def load_mlp_model(model_file):
    """返回Probe类实例，兼容draw.py接口"""
    return Probe(model_file)

# 全局probe实例缓存
_global_probe_cache = {}

# 兼容性函数，供其他脚本使用
def R_MLP(r, theta, t, model_file, geo_file=None):
    """兼容性接口，使用缓存避免重复加载模型"""
    if model_file not in _global_probe_cache:
        _global_probe_cache[model_file] = Probe(model_file)
    probe = _global_probe_cache[model_file]
    return probe.R_MLP(r, theta, t)

def lambda_MLP(r, theta, model_file, geo_file=None):
    """兼容性接口，使用缓存避免重复加载模型"""
    if model_file not in _global_probe_cache:
        _global_probe_cache[model_file] = Probe(model_file)
    probe = _global_probe_cache[model_file]
    return probe.lambda_MLP(r, theta)

def predict_pmt_response(vertex_pos, model_file):
    """预测PMT响应，使用缓存避免重复加载模型"""
    if model_file not in _global_probe_cache:
        _global_probe_cache[model_file] = Probe(model_file)
    probe = _global_probe_cache[model_file]
    
    vertex_tensor = torch.tensor(vertex_pos, dtype=torch.float32).unsqueeze(0).to(probe.device)
    from mlp import create_pmt_features
    pmt_features = create_pmt_features(vertex_pos, probe.pmt_coords, probe.pmt_angles)
    pmt_tensor = torch.tensor(pmt_features, dtype=torch.float32).unsqueeze(0).to(probe.device)
    
    with torch.no_grad():
        pe_intensity, pe_time = probe.model(vertex_tensor, pmt_tensor)
    
    pe_intensities = pe_intensity.cpu().numpy()[0]
    pe_times = pe_time.cpu().numpy()[0]
    channel_ids = probe.model_state['channel_ids']
    
    return pe_intensities, pe_times, channel_ids
