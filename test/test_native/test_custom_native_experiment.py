#!/usr/bin/env python3
"""
实验3：测试自定义 at::native 函数的可调用性
这是关键实验，用来验证 at::native 命名空间是否真的对自定义函数开放
"""

import torch
import numpy as np

def test_custom_native_experiment():
    print("🧪 实验3：测试自定义 at::native 函数")
    print("=" * 60)
    
    try:
        import experiment_custom_native
        print("✅ 成功导入 experiment_custom_native 模块")
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False
    
    # 准备测试数据
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])
    
    print(f"\n📊 测试数据:")
    print(f"a = {a}")
    print(f"b = {b}")
    
    # 测试1: 自定义 at::native 函数（通过包装器）
    print(f"\n🔬 测试1: 自定义 at::native::custom_add_native (通过包装器)")
    try:
        result1 = experiment_custom_native.test_custom_native_add(a, b)
        print(f"✅ 结果: {result1}")
        print(f"   预期: a + b + 1 = {a + b + 1}")
        print(f"   是否正确: {torch.allclose(result1, a + b + 1)}")
    except Exception as e:
        print(f"❌ 调用失败: {e}")
    
    # 测试2: 直接绑定 at::native 函数
    print(f"\n🔬 测试2: 直接绑定 at::native::custom_add_native")
    try:
        result2 = experiment_custom_native.direct_custom_native_add(a, b)
        print(f"✅ 结果: {result2}")
        print(f"   预期: a + b + 1 = {a + b + 1}")
        print(f"   是否正确: {torch.allclose(result2, a + b + 1)}")
    except Exception as e:
        print(f"❌ 调用失败: {e}")
    
    # 测试3: 普通自定义函数作为对比
    print(f"\n🔬 测试3: 普通自定义函数（非 native 命名空间）")
    try:
        result3 = experiment_custom_native.test_regular_add(a, b)
        print(f"✅ 结果: {result3}")
        print(f"   预期: a + b + 2 = {a + b + 2}")
        print(f"   是否正确: {torch.allclose(result3, a + b + 2)}")
    except Exception as e:
        print(f"❌ 调用失败: {e}")
    
    # 测试4: 自定义 at::native 乘法函数
    print(f"\n🔬 测试4: 自定义 at::native::custom_multiply_native")
    try:
        factor = 3.5
        result4 = experiment_custom_native.test_custom_native_multiply(a, factor)
        print(f"✅ 结果: {result4}")
        expected4 = a * factor + 10
        print(f"   预期: a * {factor} + 10 = {expected4}")
        print(f"   是否正确: {torch.allclose(result4, expected4)}")
    except Exception as e:
        print(f"❌ 调用失败: {e}")
    
    # 测试5: 自定义 at::native 分割函数（返回 tuple）
    print(f"\n🔬 测试5: 自定义 at::native::custom_split_native (返回 tuple)")
    try:
        large_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        result5 = experiment_custom_native.test_custom_native_split(large_tensor)
        print(f"✅ 输入: {large_tensor}")
        print(f"   第一半: {result5[0]}")
        print(f"   第二半: {result5[1]}")
        print(f"   类型: {type(result5)}")
    except Exception as e:
        print(f"❌ 调用失败: {e}")
    
    return True

def analyze_results():
    print(f"\n📋 分析结果:")
    print("=" * 60)
    
    print("如果上述测试都成功，说明：")
    print("✅ 可以在 at::native 命名空间中定义自定义函数")
    print("✅ 自定义的 at::native 函数可以被 pybind11 绑定")
    print("✅ 自定义的 at::native 函数可以从 Python 调用")
    print("✅ 这意味着 LossCTC.cpp 可以直接编译为 Python 扩展")
    
    print(f"\n如果测试失败，可能的原因：")
    print("❌ at::native 命名空间有特殊的链接要求")
    print("❌ 只有官方导出的 at::native 函数才能调用")
    print("❌ 需要特殊的编译标志或链接器设置")

if __name__ == "__main__":
    success = test_custom_native_experiment()
    if success:
        analyze_results()
