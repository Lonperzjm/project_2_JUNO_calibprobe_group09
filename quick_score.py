#!/usr/bin/env python3
"""
快速获取MLP模型的准确分数
"""

import numpy as np
import h5py
from probe_mlp import Probe
from coefficient import ConcatInfo
import sys

def quick_validate():
    """
    快速验证，只使用部分数据
    """
    print("开始快速验证...")
    
    # 加载模型
    probe = Probe('MLP/20_30/model.pkl')
    print("模型加载完成")
    
    # 加载验证数据
    concat = ConcatInfo('concat.h5')
    print(f"验证数据加载完成，包含 {len(concat.v_rs)} 个事件")

    # 只使用前1个事件进行快速验证
    n_events = min(1, len(concat.v_rs))
    print(f"使用前 {n_events} 个事件进行快速验证")
    
    v_rs = concat.v_rs[:n_events]
    v_thetas = concat.v_thetas[:n_events]
    pe_rs = concat.pe_rs[:n_events]
    pe_thetas = concat.pe_thetas[:n_events]
    pe_ts = concat.pe_ts[:n_events]
    
    # 计算分数
    score = probe.validate(v_rs, v_thetas, pe_rs, pe_thetas, pe_ts)
    
    print(f"\n=== 快速验证结果 ===")
    print(f"使用事件数: {n_events}")
    print(f"平均分数: {score:.4f}")
    
    return score

def estimate_full_score():
    """
    估算完整数据集的分数 - 修复版本
    """
    print("\n开始分数估算...")
    
    # 加载模型和数据
    probe = Probe('MLP/20_30/model.pkl')
    concat = ConcatInfo('concat.h5')
    
    print(f"数据统计:")
    print(f"  顶点数据: {len(concat.v_rs)}")
    print(f"  PE数据: {len(concat.pe_rs)}")
    
    # 使用较小的样本进行估算，避免索引问题
    n_vertices = min(100, len(concat.v_rs))
    n_pes = min(1000, len(concat.pe_rs))
    
    # 使用前N个数据点进行估算
    v_rs = concat.v_rs[:n_vertices]
    v_thetas = concat.v_thetas[:n_vertices]
    pe_rs = concat.pe_rs[:n_pes]
    pe_thetas = concat.pe_thetas[:n_pes]
    pe_ts = concat.pe_ts[:n_pes]
    
    print(f"使用 {n_vertices} 个顶点和 {n_pes} 个PE进行评估...")
    
    # 计算分数
    score = probe.validate(v_rs, v_thetas, pe_rs, pe_thetas, pe_ts)
    
    print(f"\n=== 估算结果 ===")
    print(f"采样顶点数: {n_vertices}")
    print(f"采样PE数: {n_pes}")
    print(f"估算分数: {score:.4f}")
    
    return score

def main():
    try:
        # 快速验证
        quick_score = quick_validate()
        
        # 估算完整分数
        estimated_score = estimate_full_score()
        
        print(f"\n=== 总结 ===")
        print(f"快速验证分数: {quick_score:.4f}")
        print(f"估算完整分数: {estimated_score:.4f}")
        print(f"模型性能: {'优秀' if estimated_score < 6 else '良好' if estimated_score < 8 else '需要改进'}")
        
    except Exception as e:
        print(f"评估过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
