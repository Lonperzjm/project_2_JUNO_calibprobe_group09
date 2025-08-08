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
        
        # 基本特征
        features.extend([x, y])
        
        # 主要物理特征 1: (R_PMT - x)**2 + y**2
        dist_to_pmt_sq = (R_PMT - x)**2 + y**2
        features.append(dist_to_pmt_sq)
        
        # 主要物理特征 2: y / (R_PMT - x)
        # 避免除零错误
        denominator_1 = R_PMT - x
        y_over_rpmt_minus_x = np.where(np.abs(denominator_1) > 1e-8, 
                                       y / denominator_1, 
                                       np.sign(y) * 1e8)
        features.append(y_over_rpmt_minus_x)
        
        # 主要物理特征 3: y / x
        # 避免除零错误
        y_over_x = np.where(np.abs(x) > 1e-8, 
                            y / x, 
                            np.sign(y) * 1e8)
        features.append(y_over_x)
        
        # 如果有时间特征
        if t is not None:
            t_norm = (t - self.t_min) / (self.t_max - self.t_min + 1e-8)
            features.append(t_norm)
            
            # 时间与主要物理特征的交互
            t_dist_to_pmt_sq = t_norm * dist_to_pmt_sq
            t_y_over_rpmt_minus_x = t_norm * y_over_rpmt_minus_x
            t_y_over_x = t_norm * y_over_x
            
            features.extend([t_dist_to_pmt_sq, t_y_over_rpmt_minus_x, t_y_over_x])
        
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

