#!/usr/bin/env python3
"""
测试MLP实现的简单脚本
"""
import sys
import os

def test_mlp_import():
    """测试MLP模块是否能正确导入"""
    try:
        # 测试torch是否可用
        import torch
        print(f"✓ PyTorch {torch.__version__} 可用")
        print(f"  CUDA 可用: {torch.cuda.is_available()}")
        
        # 测试其他依赖
        import pyarrow
        print(f"✓ PyArrow {pyarrow.__version__} 可用")
        
        import tqdm
        print(f"✓ tqdm 可用")
        
        # 测试MLP模块
        from mlp import ProbeMLP, create_training_data, log_likelihood_loss
        print("✓ MLP 模块导入成功")
        
        # 测试probe接口
        from probe_mlp import MLPProbe
        print("✓ MLP Probe 接口导入成功")
        
        return True
        
    except ImportError as e:
        print(f"✗ 导入错误: {e}")
        return False

def test_model_creation():
    """测试模型创建"""
    try:
        import torch
        from mlp import ProbeMLP
        
        # 创建模型
        model = ProbeMLP(hidden_size=64, num_layers=2)
        print(f"✓ 模型创建成功，参数数量: {sum(p.numel() for p in model.parameters())}")
        
        # 测试前向传播
        x = torch.randn(10, 3)  # (batch_size, features)
        y = model(x)
        print(f"✓ 前向传播成功，输出形状: {y.shape}")
        print(f"  输出范围: [{y.min().item():.4f}, {y.max().item():.4f}]")
        
        return True
        
    except Exception as e:
        print(f"✗ 模型测试失败: {e}")
        return False

def main():
    print("=" * 50)
    print("MLP 实现测试")
    print("=" * 50)
    
    success = True
    
    print("\n1. 测试依赖导入...")
    success &= test_mlp_import()
    
    print("\n2. 测试模型创建...")
    success &= test_model_creation()
    
    print("\n" + "=" * 50)
    if success:
        print("✓ 所有测试通过！MLP实现准备就绪。")
        print("\n使用方法:")
        print("  训练: make MLP/20_30/model.pkl")
        print("  评分: make score_MLP20_30")
        print("  绘图: make draw/MLP20_30.pdf")
    else:
        print("✗ 测试失败，请检查依赖安装。")
        print("\n安装依赖:")
        print("  pip install torch pyarrow tqdm")
    print("=" * 50)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
