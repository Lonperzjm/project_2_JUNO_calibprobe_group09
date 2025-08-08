'''
Return the value of the probe function, based on GBM model.
'''
import numpy as np
import pickle
from coefficient import ProbeBase
from config import *

class Probe(ProbeBase):
    def __init__(self, fn):
        with open(fn, "rb") as fin:
            models = pickle.load(fin)
        
        # 检查是否为新格式（集成模型或单模型列表）
        if "models_s" in models:
            self.models_s = models["models_s"]
            self.weights_s = models["weights_s"]
            self.models_t = models["models_t"]
            self.weights_t = models["weights_t"]
            self.is_ensemble = models.get("is_ensemble", False)
        else:
            # 兼容旧格式
            self.models_s = [models["model_s"]]
            self.weights_s = [1.0]
            self.models_t = [models["model_t"]]
            self.weights_t = [1.0]
            self.is_ensemble = False
            
        self.t_binwidth = models["t_binwidth"]
        
        # 新增的元数据
        self.feature_names_s = models.get("feature_names_s", ['x', 'y'])
        self.feature_names_t = models.get("feature_names_t", ['x', 'y', 't'])
        self.t_min = models.get("t_min", 0)
        self.t_max = models.get("t_max", 1000)

    def create_features(self, x, y, t=None, R_PMT=19500):
        """
        创建与训练时相同的基于物理意义的特征
        """
        features = []
        
        # 基本特征 - 减小x,y的权重（与训练时保持一致）
        x_weighted = x * 0.3  # 减小x的权重到30%
        y_weighted = y * 0.3  # 减小y的权重到30%
        features.extend([x_weighted, y_weighted])
        
        # 镜像参数 r: 径向距离 - 降低权重
        r = np.sqrt(x**2 + y**2) * 0.6  # 将径向距离权重降低到60%
        features.append(r)
        
        # 主要物理特征 1: (R_PMT - x)**2 + y**2
        dist_to_pmt_sq = (R_PMT - x)**2 + y**2
        features.append(dist_to_pmt_sq)
        
        # 主要物理特征 2: y / sqrt((R_PMT - x)^2 + y^2) - 正弦特征
        # 计算到PMT的距离
        dist_to_pmt = np.sqrt((R_PMT - x)**2 + y**2)
        y_sin_feature = np.where(
            dist_to_pmt > 1e-8,
            y / dist_to_pmt,
            0.0  # 当距离为0时，正弦值为0
        )
        features.append(y_sin_feature)
        
        # 如果有时间特征
        if t is not None:
            t_norm = (t - self.t_min) / (self.t_max - self.t_min + 1e-8)
            features.append(t_norm)
            
            # 时间与主要物理特征的交互 - 使用降权重的坐标和径向距离
            t_r = t_norm * r  # r已经是降权重的
            t_dist_to_pmt_sq = t_norm * dist_to_pmt_sq
            t_y_sin_feature = t_norm * y_sin_feature
            
            # 添加时间与降权重坐标的直接交互（权重更小）
            t_x_weighted = t_norm * x_weighted
            t_y_weighted = t_norm * y_weighted
            
            features.extend([t_r, t_dist_to_pmt_sq, t_y_sin_feature, t_x_weighted, t_y_weighted])
        
        return np.stack(features, axis=1)

    def predict_ensemble(self, models, weights, X):
        """
        集成预测
        """
        predictions = []
        for model in models:
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        return ensemble_pred

    def get_mu(self, rs, thetas):
        thetas[np.where(thetas > np.pi)] = 2*np.pi - thetas[np.where(thetas > np.pi)]
        shape = rs.shape
        x = (rs * np.cos(thetas)).flatten()
        y = (rs * np.sin(thetas)).flatten()

        X = self.create_features(x, y)
            
        pred = self.predict_ensemble(self.models_s, self.weights_s, X)
        result = pred.reshape(shape)  

        return result / FACTOR

    def get_lc(self, rs, thetas, ts):
        shape = rs.shape
        x = (rs * np.cos(thetas)).flatten()
        y = (rs * np.sin(thetas)).flatten()
        t = ts.flatten()
        
        X = self.create_features(x, y, t)

        pred = self.predict_ensemble(self.models_t, self.weights_t, X)
        result = pred.reshape(shape)
        return result / FACTOR / self.t_binwidth  

