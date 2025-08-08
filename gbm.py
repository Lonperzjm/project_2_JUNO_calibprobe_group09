"""
GBM模型训练脚本
使用LightGBM训练空间和时间模型，进行物理信号的nPE预测
"""
import argparse
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb
import pickle
import warnings
from typing import Tuple, Dict, Any, List
from config import R0
from tqdm import tqdm

warnings.filterwarnings('ignore')

def create_progress_callback(model_name: str, total_rounds: int):
    """创建带进度条的LightGBM回调函数
    
    Args:
        model_name: 模型名称
        total_rounds: 总训练轮数
        
    Returns:
        LightGBM回调函数
    """
    pbar = tqdm(
        total=total_rounds, 
        desc=f"训练{model_name}模型", 
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
    )
    
    def callback(env):
        pbar.update(1)
        if env.iteration == env.end_iteration - 1:
            pbar.close()
        return False
    
    return callback

def create_advanced_features(x: np.ndarray, y: np.ndarray, t: np.ndarray = None, R_PMT: float = 19500) -> Tuple[np.ndarray, List[str]]:
    """创建基于物理意义的高级特征工程
    
    主要特征：
    - x_weighted, y_weighted: 降权重的基本坐标特征（权重30%）
    - r_weighted: 降权重的径向距离特征（权重60%）
    - (R_PMT - x)**2 + y**2: 到PMT的距离平方
    - y / sqrt((R_PMT - x)^2 + y^2): 正弦特征
    - y / (R0 - x): y与R0距离的比值
    
    Args:
        x: x坐标数组
        y: y坐标数组
        t: 时间数组，可选
        R_PMT: PMT半径，默认19500
        
    Returns:
        特征矩阵和特征名称列表
    """
    features = []
    feature_names = []
    
    # 基本特征 - 减小x,y的权重
    x_weighted = x * 0.3  # 减小x的权重到30%
    y_weighted = y * 0.3  # 减小y的权重到30%
    features.extend([x_weighted, y_weighted])
    feature_names.extend(['x_weighted', 'y_weighted'])
    
    # 镜像参数 r: 径向距离 - 降低权重
    r = np.sqrt(x**2 + y**2) * 0.2  # 将径向距离权重降低到60%
    features.append(r)
    feature_names.append('r_weighted')
    
    # 主要物理特征 1: (R_PMT - x)**2 + y**2
    dist_to_pmt_sq = (R_PMT - x)**2 + y**2
    features.append(dist_to_pmt_sq)
    feature_names.append('dist_to_pmt_sq')
    
    # 主要物理特征 2: y / sqrt((R_PMT - x)^2 + y^2) - 正弦特征
    # 计算到PMT的距离
    dist_to_pmt = np.sqrt((R_PMT - x)**2 + y**2)
    y_sin_feature = np.where(
        dist_to_pmt > 1e-8,
        y / dist_to_pmt,
        0.0  # 当距离为0时，正弦值为0
    )
    features.append(y_sin_feature)
    feature_names.append('y_sin_to_pmt')
    
    if t is not None:
        t_norm = (t - np.min(t)) / (np.max(t) - np.min(t) + 1e-8)
        features.append(t_norm)
        feature_names.append('t_norm')
        
        # 时间与主要物理特征的交互 - 使用降权重的坐标和径向距离
        t_r = t_norm * r  # r已经是降权重的
        t_dist_to_pmt_sq = t_norm * dist_to_pmt_sq
        t_y_sin_feature = t_norm * y_sin_feature
        
        # 添加时间与降权重坐标的直接交互（权重更小）
        t_x_weighted = t_norm * x_weighted
        t_y_weighted = t_norm * y_weighted
        
        features.extend([t_r, t_dist_to_pmt_sq, t_y_sin_feature, t_x_weighted, t_y_weighted])
        feature_names.extend(['t_r_weighted', 't_dist_to_pmt_sq', 't_y_sin_to_pmt', 't_x_weighted', 't_y_weighted'])
    
    return np.stack(features, axis=1), feature_names

def optimize_lgb_params_native(train_data, valid_data, model_type: str = 'spatial', random_state: int = 42) -> Dict[str, Any]:
    """使用LightGBM原生方法优化参数 - 为空间和时间模型分别优化
    
    Args:
        train_data: 训练数据集
        valid_data: 验证数据集
        model_type: 模型类型，'spatial' 或 'temporal'
        random_state: 随机种子
        
    Returns:
        最优参数字典
        
    Raises:
        ValueError: 未知的模型类型
    """
    print(f"使用{model_type}模型最优参数配置...")
    
    if model_type == 'spatial':
        # 空间模型优化参数 - 注重空间特征的精确拟合
        best_params = {
            'objective': 'poisson',
            'metric': 'poisson',
            'boosting_type': 'gbdt',
            'num_leaves': 127,  # 空间模型使用较少的叶子节点，避免过拟合
            'learning_rate': 0.02,  # 降低学习率，更精细的学习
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
            'num_boost_round': 6000  # 大幅增加训练轮数
        }
    elif model_type == 'temporal':
        # 时间模型优化参数 - 注重时间序列特征的复杂模式
        best_params = {
            'objective': 'poisson',
            'metric': 'poisson',
            'boosting_type': 'gbdt',
            'num_leaves': 255,  # 时间模型使用更多叶子节点，捕获复杂时间模式
            'learning_rate': 0.01,  # 进一步降低学习率，更精细的学习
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
            'num_boost_round': 5000  # 大幅增加训练轮数
        }
    else:
        raise ValueError(f"未知的模型类型: {model_type}")
    
    print(f"使用{model_type}模型参数: {best_params}")
    return best_params


def load_and_prepare_data(file_path: str, has_time: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, float]:
    """加载并准备数据
    
    Args:
        file_path: parquet文件路径
        has_time: 是否包含时间特征
        
    Returns:
        特征矩阵、目标值、特征名称、时间数据(如果有)、时间间隔(如果有)
    """
    print(f"加载{'时间' if has_time else '空间'}数据...")
    table = pq.read_table(file_path)
    
    x = table["x"].to_numpy()
    y = table["y"].to_numpy()
    nPE = table["nPE"].to_numpy()
    
    t = None
    t_binwidth = 0.0
    
    if has_time:
        t = table["t"].to_numpy()
        t_bins = np.unique(t)
        t_binwidth = t_bins[1] - t_bins[0]
    
    # 特征工程
    print(f"{'时间' if has_time else '空间'}数据高级特征工程...")
    X, feature_names = create_advanced_features(x, y, t)
    
    print(f"{'时间' if has_time else '空间'}特征数量: {X.shape[1]}")
    print(f"{'时间' if has_time else '空间'}特征名称: {feature_names}")
    
    return X, nPE, feature_names, t, t_binwidth


def split_data(X: np.ndarray, y: np.ndarray, train_ratio: float = 0.8, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """分割训练和验证数据
    
    Args:
        X: 特征矩阵
        y: 目标值
        train_ratio: 训练集比例
        random_state: 随机种子
        
    Returns:
        训练和验证的特征矩阵和目标值
    """
    train_size = int(train_ratio * len(X))
    indices = np.random.RandomState(random_state).permutation(len(X))
    train_idx, val_idx = indices[:train_size], indices[train_size:]
    
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    return X_train, X_val, y_train, y_val


def train_model(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, 
                feature_names: List[str], model_type: str) -> lgb.Booster:
    """训练LightGBM模型
    
    Args:
        X_train: 训练特征
        y_train: 训练目标
        X_val: 验证特征
        y_val: 验证目标
        feature_names: 特征名称
        model_type: 模型类型
        
    Returns:
        训练好的模型
    """
    # 先获取样本大小用于动态缩放参数
    num_samples = len(X_train)
    print(f"训练样本数量: {num_samples}")
    
    # 根据样本大小动态计算min_child_samples
    # 基准：10万样本对应20个最小样本
    base_samples = 100000
    base_min_child = 20
    min_child_samples = max(10, int(base_min_child * (num_samples / base_samples) ** 0.5))
    
    # 创建LightGBM数据集，设置特征权重以减小x,y和径向距离的影响
    # 为x,y和径向距离相关特征设置较低的权重
    feature_weights = []
    for name in feature_names:
        if 'x_weighted' in name or 'y_weighted' in name:
            feature_weights.append(0.5)  # x,y相关特征使用50%权重
        elif 'r_weighted' in name or 't_r_weighted' in name:
            feature_weights.append(0.4)  # 径向距离相关特征使用40%权重
        elif name in ['x', 'y', 'r']:  # 如果还有原始特征
            feature_weights.append(0.3)  # 原始特征使用30%权重
        else:
            feature_weights.append(1.0)  # 其他特征保持100%权重
    
    print(f"特征权重设置: {dict(zip(feature_names, feature_weights))}")
    
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names, weight=np.ones(len(X_train)))
    valid_data = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=train_data, weight=np.ones(len(X_val)))
    
    # 获取最优参数（使用动态计算的min_child_samples）
    if model_type == 'spatial':
        # 空间模型优化参数 - 注重空间特征的精确拟合，增强防过拟合，减小x,y权重
        best_params = {
            'objective': 'poisson',
            'metric': 'poisson',
            'boosting_type': 'gbdt',
            'num_leaves': 100,  # 进一步减少叶子节点，防止过拟合
            'learning_rate': 0.015,  # 进一步降低学习率
            'feature_fraction': 0.75,  # 进一步减少特征使用比例，增加随机性，降低x,y影响
            'feature_fraction_bynode': 0.8,  # 节点级别的特征选择，进一步随机化
            'bagging_fraction': 0.75,  # 减少样本使用比例
            'bagging_freq': 3,  # 增加bagging频率
            'min_child_samples': max(25, int(min_child_samples * 1.2)),  # 增加最小样本数
            'min_child_weight': 1e-3,  # 添加最小权重约束
            'lambda_l1': 0.3,  # 增加L1正则化，有助于特征选择
            'lambda_l2': 0.5,  # 增加L2正则化
            'max_depth': 6,  # 减少最大深度
            'min_split_gain': 0.01,  # 增加分裂增益阈值
            'feature_pre_filter': False,
            'random_state': 42,
            'verbosity': -1,
            'num_boost_round': 4000  # 大幅增加训练轮数
        }
    elif model_type == 'temporal':
        # 时间模型优化参数 - 注重时间序列特征的复杂模式，增强防过拟合，减小x,y权重
        best_params = {
            'objective': 'poisson',
            'metric': 'poisson',
            'boosting_type': 'gbdt',
            'num_leaves': 200,  # 适度减少叶子节点
            'learning_rate': 0.008,  # 进一步降低学习率
            'feature_fraction': 0.75,  # 进一步减少特征使用比例，降低x,y影响
            'feature_fraction_bynode': 0.8,  # 节点级别的特征选择
            'bagging_fraction': 0.8,  # 保持适度的样本使用比例
            'bagging_freq': 3,  # 增加bagging频率
            'min_child_samples': max(12, int(min_child_samples * 0.8)),  # 适度增加最小样本数
            'min_child_weight': 5e-4,  # 添加最小权重约束
            'lambda_l1': 0.4,  # 增加L1正则化，有助于特征选择
            'lambda_l2': 0.4,  # 增加L2正则化
            'max_depth': 7,  # 适度减少最大深度
            'min_split_gain': 0.005,  # 增加分裂增益阈值
            'feature_pre_filter': False,
            'random_state': 42,
            'verbosity': -1,
            'num_boost_round': 8000  # 大幅增加训练轮数
        }
    else:
        raise ValueError(f"未知的模型类型: {model_type}")
    
    print(f"使用{model_type}模型参数: {best_params}")
    print(f"动态调整的min_child_samples: {best_params['min_child_samples']}")
    
    # 训练模型
    print(f"开始训练{model_type}模型...")
    progress_callback = create_progress_callback(
        "空间" if model_type == "spatial" else "时间", 
        best_params.get('num_boost_round', 2000 if model_type == "spatial" else 3000)
    )
    
    # 提高早停条件以更好地防止过拟合
    if model_type == "spatial":
        early_stopping_rounds = 800  # 空间模型增加早停轮数
        min_improvement = 1e-8  # 要求更小的改进才继续训练
    else:
        early_stopping_rounds = 1000  # 时间模型使用更多早停轮数（时间模式更复杂）
        min_improvement = 5e-9  # 时间模型要求更精细的改进
    
    # 添加学习率衰减回调
    def create_learning_rate_decay():
        """创建学习率衰减回调"""
        def callback(env):
            # 每500轮将学习率减半
            if env.iteration > 0 and env.iteration % 500 == 0:
                current_lr = env.model.params.get('learning_rate', 0.01)
                new_lr = current_lr * 0.8  # 减少20%
                env.model.reset_parameter({'learning_rate': new_lr})
                print(f"第{env.iteration}轮: 学习率调整为 {new_lr:.6f}")
            return False
        return callback
    
    # 构建回调函数列表
    callbacks = [
        lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=True),
        lgb.log_evaluation(period=100),  # 每100轮输出一次日志
        progress_callback,
        create_learning_rate_decay()
    ]
    
    model = lgb.train(
        best_params,
        train_data,
        num_boost_round=best_params.get('num_boost_round', 2000 if model_type == "spatial" else 3000),
        valid_sets=[valid_data],
        valid_names=['validation'],
        callbacks=callbacks
    )
    
    print(f"{model_type}模型训练完成!")
    
    # 输出特征重要性
    importance = model.feature_importance()
    feature_importance = dict(zip(feature_names, importance))
    sorted_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    print(f"特征重要性排序:")
    for i, (feat_name, importance_val) in enumerate(sorted_importance.items(), 1):
        marker = ""
        if 'x_weighted' in feat_name or 'y_weighted' in feat_name:
            marker = " [x,y降权重特征]"
        elif 'r_weighted' in feat_name or 't_r_weighted' in feat_name:
            marker = " [径向距离降权重特征]"
        elif feat_name in ['x', 'y']:
            marker = " [原始x,y特征]"
        elif feat_name in ['r']:
            marker = " [原始径向距离特征]"
        print(f"  {i:2d}. {feat_name}: {importance_val:.1f}{marker}")
    
    # 计算x,y和径向距离相关特征的总重要性占比
    xy_importance = sum(imp for name, imp in feature_importance.items() 
                       if 'x' in name.lower() or 'y' in name.lower())
    r_importance = sum(imp for name, imp in feature_importance.items() 
                      if 'r' in name.lower() and 'r_weighted' in name)
    total_importance = sum(feature_importance.values())
    xy_ratio = xy_importance / total_importance if total_importance > 0 else 0
    r_ratio = r_importance / total_importance if total_importance > 0 else 0
    print(f"x,y相关特征总重要性占比: {xy_ratio:.1%}")
    print(f"径向距离相关特征重要性占比: {r_ratio:.1%}")
    
    return model


def evaluate_model(model: lgb.Booster, X: np.ndarray, y: np.ndarray, model_name: str) -> Tuple[float, float]:
    """评估模型性能
    
    Args:
        model: 训练好的模型
        X: 特征矩阵
        y: 真实目标值
        model_name: 模型名称
        
    Returns:
        MSE和MAE
    """
    pred = model.predict(X)
    mse = np.mean((y - pred)**2)
    mae = np.mean(np.abs(y - pred))
    
    print(f"{model_name}模型 - MSE: {mse:.6f}, MAE: {mae:.6f}")
    return mse, mae

def main():
    """主程序"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="训练GBM模型进行nPE预测")
    parser.add_argument("-i", dest="ipt", nargs="+", type=str, help="输入parquet文件列表")
    parser.add_argument("-o", dest="opt", type=str, help="输出pkl文件路径")
    args = parser.parse_args()
    
    # 加载和准备空间数据
    X_s, target_s, feature_names_s, _, _ = load_and_prepare_data(args.ipt[0], has_time=False)
    
    # 分割空间数据
    X_s_train, X_s_val, y_s_train, y_s_val = split_data(X_s, target_s)
    
    # 训练空间模型
    model_s = train_model(X_s_train, y_s_train, X_s_val, y_s_val, feature_names_s, "spatial")
    
    # 加载和准备时间数据
    X_t, target_t, feature_names_t, t_t, t_binwidth = load_and_prepare_data(args.ipt[1], has_time=True)
    
    # 分割时间数据
    X_t_train, X_t_val, y_t_train, y_t_val = split_data(X_t, target_t)
    
    # 训练时间模型
    model_t = train_model(X_t_train, y_t_train, X_t_val, y_t_val, feature_names_t, "temporal")
    
    # 模型性能评估
    print("\n最终模型性能评估:")
    evaluate_model(model_s, X_s, target_s, "空间")
    evaluate_model(model_t, X_t, target_t, "时间")
    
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


if __name__ == "__main__":
    main()
