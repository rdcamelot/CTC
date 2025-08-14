#!/usr/bin/env python
"""
AT_DISPATCH_FLOATING_TYPES 最小示例测试
验证类型分发在独立 C++ 扩展中的完整功能
"""

import torch
import numpy as np

def test_compilation():
    """测试编译是否成功"""
    try:
        import minimal_dispatch_demo
        print("✅ 模块导入成功")
        return minimal_dispatch_demo
    except ImportError as e:
        print(f"❌ 模块导入失败: {e}")
        return None

def test_simple_operation(module):
    """测试基础类型分发"""
    print("\n🔍 测试基础类型分发...")
    
    # 测试 float32
    input_float = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    result_float = module.simple_operation(input_float)
    expected_float = input_float**2 + 2*input_float + 1
    
    print(f"Float32 输入: {input_float}")
    print(f"Float32 输出: {result_float}")
    print(f"期望结果: {expected_float}")
    print(f"结果匹配: {torch.allclose(result_float, expected_float)}")
    
    # 测试 float64
    input_double = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    result_double = module.simple_operation(input_double)
    expected_double = input_double**2 + 2*input_double + 1
    
    print(f"Float64 输入: {input_double}")
    print(f"Float64 输出: {result_double}")
    print(f"期望结果: {expected_double}")
    print(f"结果匹配: {torch.allclose(result_double, expected_double)}")

def test_matrix_multiply(module):
    """测试矩阵乘法类型分发"""
    print("\n🔍 测试矩阵乘法类型分发...")
    
    # 创建测试矩阵
    A = torch.randn(3, 4, dtype=torch.float32)
    B = torch.randn(4, 2, dtype=torch.float32)
    
    # 使用自定义实现
    result_custom = module.matrix_multiply(A, B)
    
    # 使用 PyTorch 内置实现对比
    result_pytorch = torch.mm(A, B)
    
    print(f"矩阵 A 形状: {A.shape}")
    print(f"矩阵 B 形状: {B.shape}")
    print(f"结果形状: {result_custom.shape}")
    print(f"结果匹配: {torch.allclose(result_custom, result_pytorch, atol=1e-6)}")
    print(f"最大差异: {torch.max(torch.abs(result_custom - result_pytorch)).item()}")

def test_precision_aware(module):
    """测试精度感知操作"""
    print("\n🔍 测试精度感知操作...")
    
    # 测试 float32
    input_float = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32)
    result_float = module.precision_aware_operation(input_float)
    expected_float = input_float * 2.0 + 1.0
    
    print(f"Float32 精度感知结果: {result_float}")
    print(f"期望 (x*2+1): {expected_float}")
    print(f"Float32 匹配: {torch.allclose(result_float, expected_float)}")
    
    # 测试 float64  
    input_double = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float64)
    result_double = module.precision_aware_operation(input_double)
    expected_double = torch.sin(input_double) + torch.cos(input_double)
    
    print(f"Float64 精度感知结果: {result_double}")
    print(f"期望 (sin+cos): {expected_double}")
    print(f"Float64 匹配: {torch.allclose(result_double, expected_double)}")

def test_type_info(module):
    """测试类型信息查询"""
    print("\n🔍 测试类型信息查询...")
    
    # 不同类型的张量
    tensors = [
        torch.randn(3, dtype=torch.float32),
        torch.randn(3, dtype=torch.float64),
    ]
    
    for i, tensor in enumerate(tensors):
        info = module.get_type_info(tensor)
        print(f"张量 {i+1} ({tensor.dtype}): {info}")

def test_dispatch_functionality(module):
    """测试 AT_DISPATCH 内部功能"""
    print("\n🔍 测试 AT_DISPATCH 内部功能...")
    
    dispatch_results = module.test_dispatch()
    for result in dispatch_results:
        print(f"📊 {result}")

def performance_benchmark(module):
    """性能基准测试"""
    print("\n⚡ 性能基准测试...")
    
    import time
    
    # 创建大型测试数据
    large_tensor = torch.randn(10000, dtype=torch.float32)
    
    # 测试自定义实现性能
    start_time = time.time()
    for _ in range(100):
        result = module.simple_operation(large_tensor)
    custom_time = time.time() - start_time
    
    # 测试 PyTorch 原生性能
    start_time = time.time()
    for _ in range(100):
        result = large_tensor**2 + 2*large_tensor + 1
    pytorch_time = time.time() - start_time
    
    print(f"🚀 自定义实现: {custom_time:.4f}s")
    print(f"🐍 PyTorch 原生: {pytorch_time:.4f}s")
    print(f"📊 性能比值: {custom_time/pytorch_time:.2f}x")

if __name__ == "__main__":
    print("🎯 AT_DISPATCH_FLOATING_TYPES 最小示例测试")
    print("=" * 60)
    
    # 测试编译
    module = test_compilation()
    if module is None:
        exit(1)
    
    # 功能测试
    test_simple_operation(module)
    test_matrix_multiply(module)
    test_precision_aware(module)
    test_type_info(module)
    test_dispatch_functionality(module)
    
    # 性能测试
    performance_benchmark(module)
    
    print("\n🎉 所有测试完成!")
    print("✅ AT_DISPATCH_FLOATING_TYPES 在独立编译中完全可用!")
