#!/usr/bin/env python3
"""
快速测试新MLP模型的分数
"""

import numpy as np
from probe_mlp import R_MLP, lambda_MLP
import h5py
from tqdm import tqdm

def quick_score_test():
    """
    快速测试模型评分
    """
    model_file = "MLP/20_30/model.pkl"
    
    # 测试几个简单的位置
    test_positions = [
        (0.1, 0.5),     # r=0.1, theta=0.5
        (0.3, 1.0),     # r=0.3, theta=1.0  
        (0.5, 1.5),     # r=0.5, theta=1.5
        (0.7, 2.0),     # r=0.7, theta=2.0
        (0.9, 2.5),     # r=0.9, theta=2.5
    ]
    
    print("=== MLP_NEW 快速评分测试 ===")
    
    scores = []
    for r, theta in test_positions:
        try:
            # 测试R函数在几个时间点
            R_t50 = R_MLP(r, theta, 50, model_file)
            R_t100 = R_MLP(r, theta, 100, model_file)
            R_t200 = R_MLP(r, theta, 200, model_file)
            
            # 测试lambda函数
            lambda_val = lambda_MLP(r, theta, model_file)
            
            print(f"位置 (r={r}, θ={theta:.1f}):")
            print(f"  R(t=50)  = {R_t50:.2e}")
            print(f"  R(t=100) = {R_t100:.2e}")
            print(f"  R(t=200) = {R_t200:.2e}")
            print(f"  λ(r,θ)   = {lambda_val:.2e}")
            
            # 简单分数：-log(R) + lambda (类似negative log likelihood)
            simple_score = -np.log(max(R_t100, 1e-10)) + np.log(max(lambda_val, 1e-10))
            scores.append(simple_score)
            print(f"  简单分数 = {simple_score:.4f}")
            print()
            
        except Exception as e:
            print(f"评估位置 ({r}, {theta}) 时出错: {e}")
            continue
    
    if scores:
        avg_score = np.mean(scores)
        print(f"平均分数: {avg_score:.4f}")
        print(f"分数范围: {min(scores):.4f} - {max(scores):.4f}")
    else:
        print("没有成功评估的位置")

def compare_with_training_data():
    """
    使用训练数据进行简单对比
    """
    print("\n=== 训练数据一致性检查 ===")
    
    # 使用训练时的一个位置
    r_test = 0.5
    theta_test = 1.0
    model_file = "MLP/20_30/model.pkl"
    
    try:
        from probe_mlp import predict_pmt_response
        
        # 转换为笛卡尔坐标
        x = r_test * np.cos(theta_test)
        y = r_test * np.sin(theta_test)
        z = 0.0
        
        pe_intensities, pe_times, channel_ids = predict_pmt_response([x, y, z], model_file)
        
        print(f"测试位置: r={r_test}, θ={theta_test}")
        print(f"预测结果:")
        print(f"  总PMT数: {len(pe_intensities)}")
        print(f"  总PE强度: {pe_intensities.sum():.2f}")
        print(f"  最大PE强度: {pe_intensities.max():.2f}")
        print(f"  平均时间: {pe_times.mean():.2f} ns")
        print(f"  时间范围: {pe_times.min():.2f} - {pe_times.max():.2f} ns")
        
        # 检查物理合理性
        if pe_intensities.sum() > 0:
            print("✓ 模型产生了正的PE预测")
        else:
            print("✗ 模型没有产生PE预测")
            
        if pe_times.mean() > 0:
            print("✓ 时间预测为正")
        else:
            print("✗ 时间预测异常")
            
    except Exception as e:
        print(f"测试失败: {e}")

def model_consistency_check():
    """
    模型一致性检查
    """
    print("\n=== 模型一致性检查 ===")
    
    model_file = "MLP/20_30/model.pkl"
    
    # 检查R函数在不同时间的行为
    r, theta = 0.5, 1.0
    times = [10, 50, 100, 200, 500, 1000]
    
    print(f"R(r={r}, θ={theta}, t) 在不同时间的值:")
    
    R_values = []
    for t in times:
        try:
            R_val = R_MLP(r, theta, t, model_file)
            R_values.append(R_val)
            print(f"  t={t:4d}: R = {R_val:.2e}")
        except Exception as e:
            print(f"  t={t:4d}: 错误 - {e}")
            R_values.append(0)
    
    # 检查是否随时间变化合理
    if len(R_values) > 1:
        variations = [abs(R_values[i+1] - R_values[i]) for i in range(len(R_values)-1)]
        print(f"时间变化特征: 最大变化 = {max(variations):.2e}")

def main():
    quick_score_test()
    compare_with_training_data() 
    model_consistency_check()

if __name__ == "__main__":
    main()
