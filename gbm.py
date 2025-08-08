import argparse
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb
import pickle
import warnings
from config import R0
warnings.filterwarnings('ignore')

def create_advanced_features(x, y, t=None, R_PMT=19500):
    """
    创建基于物理意义的高级特征工程
    主要特征：
    - (R_PMT - x)**2 + y**2
    - y / (R_PMT - x) 
    - y / x
    - y / (R0 - x)
    """
    features = []
    feature_names = []
    
    # 基本特征
    features.extend([x, y])
    feature_names.extend(['x', 'y'])
    
    # 主要物理特征 1: (R_PMT - x)**2 + y**2
    dist_to_pmt_sq = (R_PMT - x)**2 + y**2
    features.append(dist_to_pmt_sq)
    feature_names.append('dist_to_pmt_sq')
    
    # 主要物理特征 2: y / (R_PMT - x)
    # 避免除零错误
    denominator_1 = R_PMT - x
    y_over_rpmt_minus_x = np.where(np.abs(denominator_1) > 1e-8, 
                                   y / denominator_1, 
                                   np.sign(y) * 1e8)
    features.append(y_over_rpmt_minus_x)
    feature_names.append('y_over_rpmt_minus_x')
    
    # 主要物理特征 3: y / x
    # 避免除零错误
    y_over_x = np.where(np.abs(x) > 1e-8, 
                        y / x, 
                        np.sign(y) * 1e8)
    features.append(y_over_x)
    feature_names.append('y_over_x')
    
    # 主要物理特征 4: y / (R0 - x)
    # 避免除零错误
    denominator_r0 = R0 - x
    y_over_r0_minus_x = np.where(np.abs(denominator_r0) > 1e-8, 
                                 y / denominator_r0, 
                                 np.sign(y) * 1e8)
    features.append(y_over_r0_minus_x)
    feature_names.append('y_over_r0_minus_x')
    
    # 如果有时间特征
    if t is not None:
        t_norm = (t - np.min(t)) / (np.max(t) - np.min(t) + 1e-8)
        features.append(t_norm)
        feature_names.append('t_norm')
        
        # 时间与主要物理特征的交互
        t_dist_to_pmt_sq = t_norm * dist_to_pmt_sq
        t_y_over_rpmt_minus_x = t_norm * y_over_rpmt_minus_x
        t_y_over_x = t_norm * y_over_x
        t_y_over_r0_minus_x = t_norm * y_over_r0_minus_x
        
        features.extend([t_dist_to_pmt_sq, t_y_over_rpmt_minus_x, t_y_over_x, t_y_over_r0_minus_x])
        feature_names.extend(['t_dist_to_pmt_sq', 't_y_over_rpmt_minus_x', 't_y_over_x', 't_y_over_r0_minus_x'])
    
    return np.stack(features, axis=1), feature_names

def optimize_lgb_params_native(train_data, valid_data, model_type='spatial', random_state=42):
    """
    使用LightGBM原生方法优化参数 - 为空间和时间模型分别优化
    """
    print(f"使用{model_type}模型最优参数配置...")
    
    if model_type == 'spatial':
        # 空间模型优化参数 - 注重空间特征的精确拟合
        best_params = {
            'objective': 'poisson',
            'metric': 'poisson',
            'boosting_type': 'gbdt',
            'num_leaves': 127,  # 空间模型使用较少的叶子节点，避免过拟合
            'learning_rate': 0.05,  # 较高的学习率，空间特征相对稳定
            'feature_fraction': 0.9,  # 空间特征较少，使用更多特征
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_child_samples': 20,  # 增加最小样本数，提高泛化能力
            'lambda_l1': 0.1,  # 较小的L1正则化
            'lambda_l2': 0.3,  # 较大的L2正则化，避免过拟合
            'max_depth': 7,
            'feature_pre_filter': False,
            'random_state': random_state,
            'verbosity': -1,
            'num_boost_round': 800
        }
    elif model_type == 'temporal':
        # 时间模型优化参数 - 注重时间序列特征的复杂模式
        best_params = {
            'objective': 'poisson',
            'metric': 'poisson',
            'boosting_type': 'gbdt',
            'num_leaves': 255,  # 时间模型使用更多叶子节点，捕获复杂时间模式
            'learning_rate': 0.02,  # 较低的学习率，时间特征更复杂
            'feature_fraction': 0.85,  # 时间特征较多，适度特征选择
            'bagging_fraction': 0.85,
            'bagging_freq': 5,
            'min_child_samples': 15,  # 较小的最小样本数，捕获细粒度时间模式
            'lambda_l1': 0.2,
            'lambda_l2': 0.2,
            'max_depth': 8,  # 更深的树，捕获时间的复杂交互
            'feature_pre_filter': False,
            'random_state': random_state,
            'verbosity': -1,
            'num_boost_round': 1200  # 更多轮次，充分学习时间模式
        }
    else:
        raise ValueError(f"未知的模型类型: {model_type}")
    
    print(f"使用{model_type}模型参数: {best_params}")
    return best_params

# 主程序
psr = argparse.ArgumentParser()
psr.add_argument("-i", dest="ipt", nargs="+", type=str, help="input parquet files")
psr.add_argument("-o", dest="opt", type=str, help="output pkl file")
args = psr.parse_args()

print("加载空间数据...")
table_s = pq.read_table(args.ipt[0])
x_s = table_s["x"].to_numpy()
y_s = table_s["y"].to_numpy()
nPE_s = table_s["nPE"].to_numpy()

# 高级特征工程
print("空间数据高级特征工程...")
X_s, feature_names_s = create_advanced_features(x_s, y_s)
target_s = nPE_s

print(f"空间特征数量: {X_s.shape[1]}")
print(f"空间特征名称: {feature_names_s}")

# 分割数据
train_size = int(0.8 * len(X_s))
indices = np.random.RandomState(42).permutation(len(X_s))
train_idx, val_idx = indices[:train_size], indices[train_size:]

X_s_train, X_s_val = X_s[train_idx], X_s[val_idx]
y_s_train, y_s_val = target_s[train_idx], target_s[val_idx]

# 创建LightGBM数据集
train_data_s = lgb.Dataset(X_s_train, label=y_s_train, feature_name=feature_names_s)
valid_data_s = lgb.Dataset(X_s_val, label=y_s_val, feature_name=feature_names_s, reference=train_data_s)

# 训练空间模型
best_params_s = optimize_lgb_params_native(train_data_s, valid_data_s, model_type='spatial')
model_s = lgb.train(
    best_params_s,
    train_data_s,
    num_boost_round=best_params_s.get('num_boost_round', 800),
    valid_sets=[valid_data_s],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
)
    
print("空间模型训练完成!")
importance = model_s.feature_importance()
feature_importance = dict(zip(feature_names_s, importance))
print(f"特征重要性: {dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))}")

print("加载时间数据...")
table_t = pq.read_table(args.ipt[1])
x_t = table_t["x"].to_numpy()
y_t = table_t["y"].to_numpy()
t_t = table_t["t"].to_numpy()
nPE_t = table_t["nPE"].to_numpy()

t_bins = np.unique(t_t)
t_binwidth = t_bins[1] - t_bins[0]

# 高级特征工程
print("时间数据高级特征工程...")
X_t, feature_names_t = create_advanced_features(x_t, y_t, t_t)
target_t = nPE_t

print(f"时间特征数量: {X_t.shape[1]}")
print(f"时间特征名称: {feature_names_t}")

# 分割数据
train_size = int(0.8 * len(X_t))
indices = np.random.RandomState(42).permutation(len(X_t))
train_idx, val_idx = indices[:train_size], indices[train_size:]

X_t_train, X_t_val = X_t[train_idx], X_t[val_idx]
y_t_train, y_t_val = target_t[train_idx], target_t[val_idx]

# 创建LightGBM数据集
train_data_t = lgb.Dataset(X_t_train, label=y_t_train, feature_name=feature_names_t)
valid_data_t = lgb.Dataset(X_t_val, label=y_t_val, feature_name=feature_names_t, reference=train_data_t)

# 训练时间模型
print("使用最优参数训练时间模型...")
best_params_t = optimize_lgb_params_native(train_data_t, valid_data_t, model_type='temporal')
model_t = lgb.train(
    best_params_t,
    train_data_t,
    num_boost_round=best_params_t.get('num_boost_round', 1200),
    valid_sets=[valid_data_t],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
)

print("时间模型训练完成!")
importance = model_t.feature_importance()
feature_importance = dict(zip(feature_names_t, importance))
print(f"特征重要性: {dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))}")

# 模型性能评估
print("\n最终模型性能评估:")
s_pred_full = model_s.predict(X_s)
t_pred_full = model_t.predict(X_t)

s_mse = np.mean((target_s - s_pred_full)**2)
s_mae = np.mean(np.abs(target_s - s_pred_full))
t_mse = np.mean((target_t - t_pred_full)**2)
t_mae = np.mean(np.abs(target_t - t_pred_full))

print(f"空间模型 - MSE: {s_mse:.6f}, MAE: {s_mae:.6f}")
print(f"时间模型 - MSE: {t_mse:.6f}, MAE: {t_mae:.6f}")

# 保存模型和元数据
model_data = {
    "models_s": [model_s],
    "weights_s": [1.0],
    "models_t": [model_t], 
    "weights_t": [1.0],
    "t_binwidth": t_binwidth,
    "feature_names_s": feature_names_s,
    "feature_names_t": feature_names_t,
    "t_min": t_t.min(),
    "t_max": t_t.max(),
    "is_ensemble": False
}

print(f"保存模型到 {args.opt}...")
with open(args.opt, "wb") as fout:
    pickle.dump(model_data, fout)

print("训练完成!")
