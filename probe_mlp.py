'''
Return the value of the probe function, based on MLP model.
Compatible with GAM/GBM interface.
'''
import numpy as np
import pickle
import torch
from coefficient import ProbeBase
from config import *

class Probe(ProbeBase):
    """
    MLP Probe类 - 与GAM/GBM接口完全兼容
    """
    
    def __init__(self, fn):
        """
        加载MLP模型
        
        Args:
            fn: str, 模型文件路径
        """
        with open(fn, "rb") as fin:
            models = pickle.load(fin)
        
        # 提取模型组件（与GBM格式兼容）
        self.model_s = models["model_s"]
        self.model_t = models["model_t"]
        self.t_binwidth = models["t_binwidth"]
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 如果有原始PyTorch模型，也加载它以备用
        if "mlp_state_dict" in models and "mlp_config" in models:
            from mlp import PhotonPropagationMLP
            self.raw_model = PhotonPropagationMLP(**models["mlp_config"])
            self.raw_model.load_state_dict(models["mlp_state_dict"])
            self.raw_model.to(self.device)
            self.raw_model.eval()
        else:
            self.raw_model = None

    def get_mu(self, rs, thetas):
        """
        获取空间PE强度预测 - 与GAM/GBM接口完全一致
        
        Args:
            rs: ndarray, 径向坐标
            thetas: ndarray, 角度坐标
        
        Returns:
            result: ndarray, PE强度预测 / FACTOR
        """
        # 处理角度范围（与GAM一致）
        thetas[np.where(thetas > np.pi)] = 2*np.pi - thetas[np.where(thetas > np.pi)]
        
        shape = rs.shape
        x = (rs * np.cos(thetas)).flatten()
        y = (rs * np.sin(thetas)).flatten()

        # 创建输入特征：[x, y, log_nEV]
        log_nEV = np.zeros_like(x)  # 与GAM/GBM保持一致
        X = np.stack([x, y, log_nEV], axis=1)
        
        # 预测（使用空间模型）
        pred = self.model_s.predict(X)
        result = pred.reshape(shape)

        return result / FACTOR

    def get_lc(self, rs, thetas, ts):
        """
        获取时间演化预测 - 与GAM/GBM接口完全一致
        
        Args:
            rs: ndarray, 径向坐标
            thetas: ndarray, 角度坐标  
            ts: ndarray, 时间坐标
        
        Returns:
            result: ndarray, 时间演化预测 / FACTOR / t_binwidth
        """
        shape = rs.shape
        x = (rs * np.cos(thetas)).flatten()
        y = (rs * np.sin(thetas)).flatten()
        t = ts.flatten()
        
        # 创建输入特征：[x, y, t, log_nEV]
        log_nEV = np.zeros_like(x)  # 与GAM/GBM保持一致
        X = np.stack([x, y, t, log_nEV], axis=1)
        
        # 预测（使用时间模型）
        pred = self.model_t.predict(X)
        result = pred.reshape(shape)
        
        return result / FACTOR / self.t_binwidth

    def predict_spatial(self, x, y, log_nEV=0.0):
        """
        空间预测的便捷接口
        
        Args:
            x: float or ndarray, x坐标
            y: float or ndarray, y坐标
            log_nEV: float, log(nEV)值
        
        Returns:
            predictions: float or ndarray, PE强度预测
        """
        if np.isscalar(x):
            x, y = np.array([x]), np.array([y])
        
        log_nEV_array = np.full_like(x, log_nEV)
        X = np.stack([x, y, log_nEV_array], axis=1)
        
        pred = self.model_s.predict(X)
        return pred if len(pred) > 1 else pred[0]

    def predict_temporal(self, x, y, t, log_nEV=0.0):
        """
        时间预测的便捷接口
        
        Args:
            x: float or ndarray, x坐标
            y: float or ndarray, y坐标
            t: float or ndarray, 时间
            log_nEV: float, log(nEV)值
        
        Returns:
            predictions: float or ndarray, PE强度预测
        """
        if np.isscalar(x):
            x, y, t = np.array([x]), np.array([y]), np.array([t])
        
        log_nEV_array = np.full_like(x, log_nEV)
        X = np.stack([x, y, t, log_nEV_array], axis=1)
        
        pred = self.model_t.predict(X)
        return pred if len(pred) > 1 else pred[0]

    def get_model_info(self):
        """
        获取模型信息
        
        Returns:
            dict: 模型信息
        """
        info = {
            'model_type': 'MLP',
            't_binwidth': self.t_binwidth,
            'device': str(self.device)
        }
        
        if hasattr(self, 'raw_model') and self.raw_model is not None:
            info.update({
                'hidden_size': self.raw_model.hidden_size,
                'num_layers': self.raw_model.num_layers,
                'total_parameters': sum(p.numel() for p in self.raw_model.parameters())
            })
        
        return info

    def validate_predictions(self, test_rs, test_thetas, test_ts=None):
        """
        验证预测结果
        
        Args:
            test_rs: ndarray, 测试径向坐标
            test_thetas: ndarray, 测试角度坐标
            test_ts: ndarray, 可选的测试时间坐标
        
        Returns:
            dict: 验证结果
        """
        results = {}
        
        # 空间预测验证
        mu_pred = self.get_mu(test_rs, test_thetas)
        results['spatial'] = {
            'mean': np.mean(mu_pred),
            'std': np.std(mu_pred),
            'min': np.min(mu_pred),
            'max': np.max(mu_pred),
            'has_nan': np.any(np.isnan(mu_pred)),
            'has_inf': np.any(np.isinf(mu_pred)),
            'has_negative': np.any(mu_pred < 0)
        }
        
        # 时间预测验证（如果提供时间）
        if test_ts is not None:
            lc_pred = self.get_lc(test_rs, test_thetas, test_ts)
            results['temporal'] = {
                'mean': np.mean(lc_pred),
                'std': np.std(lc_pred),
                'min': np.min(lc_pred),
                'max': np.max(lc_pred),
                'has_nan': np.any(np.isnan(lc_pred)),
                'has_inf': np.any(np.isinf(lc_pred)),
                'has_negative': np.any(lc_pred < 0)
            }
        
        return results

# 兼容性函数，与现有代码保持一致
def load_mlp_probe(model_file):
    """
    加载MLP Probe实例
    
    Args:
        model_file: str, 模型文件路径
    
    Returns:
        Probe: MLP Probe实例
    """
    return Probe(model_file)

# 全局函数接口（与GAM/GBM保持一致）
def MLP_mu(rs, thetas, model_file):
    """
    全局空间预测函数
    
    Args:
        rs: ndarray, 径向坐标
        thetas: ndarray, 角度坐标
        model_file: str, 模型文件路径
    
    Returns:
        ndarray: PE强度预测
    """
    probe = Probe(model_file)
    return probe.get_mu(rs, thetas)

def MLP_lc(rs, thetas, ts, model_file):
    """
    全局时间预测函数
    
    Args:
        rs: ndarray, 径向坐标
        thetas: ndarray, 角度坐标
        ts: ndarray, 时间坐标
        model_file: str, 模型文件路径
    
    Returns:
        ndarray: 时间演化预测
    """
    probe = Probe(model_file)
    return probe.get_lc(rs, thetas, ts)
