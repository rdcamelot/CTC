#!/usr/bin/env python3
"""
实验：验证使用聚合头文件 ATen/Functions.h 是否能解决头文件同步问题
目的：检查是否可以通过避免具体的操作头文件来解决编译问题
"""

import torch
import os
from pathlib import Path

def check_aggregate_headers():
    """检查聚合头文件的存在性和内容"""
    
    print("🔍 实验：聚合头文件解决方案验证")
    print("=" * 60)
    
    # 获取PyTorch include路径
    torch_path = Path(torch.__file__).parent
    include_path = torch_path / "include"
    
    # 检查聚合头文件
    aggregate_headers = [
        "ATen/Functions.h",
        "ATen/NativeFunctions.h"
    ]
    
    print("📋 检查聚合头文件:")
    print("-" * 40)
    
    for header in aggregate_headers:
        header_path = include_path / header
        exists = header_path.exists()
        status = "✅" if exists else "❌"
        
        print(f"{status} {header}")
        
        if exists:
            # 读取文件大小
            size = header_path.stat().st_size
            print(f"   📊 大小: {size:,} bytes")
            
            # 检查是否包含CTC相关声明
            try:
                with open(header_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                
                # 搜索CTC相关函数声明
                ctc_functions = ['ctc_loss', '_ctc_loss', 'ctc_loss_cpu']
                found_ctc = []
                
                for func in ctc_functions:
                    if func in content:
                        found_ctc.append(func)
                
                if found_ctc:
                    print(f"   ✅ 包含CTC函数: {', '.join(found_ctc)}")
                    
                    # 查找具体的函数声明
                    lines = content.split('\n')
                    for i, line in enumerate(lines):
                        if 'ctc_loss' in line and ('(' in line or ';' in line):
                            print(f"   📍 第{i+1}行: {line.strip()[:80]}...")
                            break
                else:
                    print(f"   ❌ 未找到CTC相关函数")
                    
            except Exception as e:
                print(f"   ⚠️  读取失败: {e}")
        print()

def check_at_per_operator_headers_flag():
    """检查AT_PER_OPERATOR_HEADERS标志的定义状态"""
    
    print("🔬 检查编译标志状态:")
    print("-" * 40)
    
    # 检查PyTorch的编译配置
    try:
        # 尝试获取PyTorch的编译信息
        print(f"PyTorch版本: {torch.__version__}")
        print(f"构建信息: {torch.version.debug}")
        print(f"编译器信息: {torch.version.git_version}")
        
        # 检查C++扩展的默认包含路径
        try:
            from torch.utils import cpp_extension
            include_paths = cpp_extension.include_paths()
            print(f"\n📂 C++扩展包含路径:")
            for i, path in enumerate(include_paths):
                print(f"   {i+1}. {path}")
        except Exception as e:
            print(f"❌ 无法获取C++扩展路径: {e}")
            
    except Exception as e:
        print(f"❌ 无法获取PyTorch构建信息: {e}")

def test_compilation_approach():
    """测试不同的编译方法"""
    
    print(f"\n🧪 编译方法测试:")
    print("-" * 40)
    
    print("方法1: 使用AT_PER_OPERATOR_HEADERS (当前LossCTC.cpp方式)")
    print("```cpp")
    print("#define TORCH_ASSERT_ONLY_METHOD_OPERATORS")
    print("#ifndef AT_PER_OPERATOR_HEADERS")
    print("#include <ATen/Functions.h>")
    print("#include <ATen/NativeFunctions.h>")
    print("#else")
    print("#include <ATen/ops/_ctc_loss.h>")
    print("// ... 具体操作头文件")
    print("#endif")
    print("```")
    
    print(f"\n方法2: 强制使用聚合头文件")
    print("```cpp")
    print("#define TORCH_ASSERT_ONLY_METHOD_OPERATORS")
    print("// 强制不定义 AT_PER_OPERATOR_HEADERS")
    print("#ifdef AT_PER_OPERATOR_HEADERS")
    print("#undef AT_PER_OPERATOR_HEADERS")
    print("#endif")
    print("#include <ATen/Functions.h>")
    print("#include <ATen/NativeFunctions.h>")
    print("```")
    
    print(f"\n方法3: 混合方式")
    print("```cpp")
    print("#include <ATen/Functions.h>       // 获取所有函数声明")
    print("#include <ATen/NativeFunctions.h> // 获取所有native函数声明")
    print("// 不包含具体的操作头文件，避免签名冲突")
    print("```")

def analyze_pros_and_cons():
    """分析优缺点"""
    
    print(f"\n📊 方案分析:")
    print("=" * 60)
    
    print("🎯 使用聚合头文件的优势:")
    print("✅ 避免具体操作头文件的签名冲突")
    print("✅ 包含所有ATen函数声明，功能完整")
    print("✅ 不依赖自动生成的头文件")
    print("✅ 更简单的包含策略")
    
    print(f"\n⚠️  可能的问题:")
    print("❌ 编译时间可能更长（包含更多声明）")
    print("❌ 可能存在名称冲突风险")
    print("❌ 某些函数可能仍然需要具体的操作头文件")
    print("❌ PyTorch的调度机制可能需要特定的头文件")
    
    print(f"\n🔍 需要验证的关键点:")
    print("1. ATen/Functions.h 是否包含所有CTC相关声明")
    print("2. 是否可以成功调用at::_ctc_loss等函数")
    print("3. 编译是否能通过且无链接错误")
    print("4. 运行时是否能正确调度到PyTorch的实现")

def create_test_compilation():
    """创建测试编译文件"""
    
    print(f"\n🛠️  创建测试编译文件:")
    print("-" * 40)
    
    test_code = '''
// 测试文件：验证聚合头文件方法
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

// 强制使用聚合头文件
#ifdef AT_PER_OPERATOR_HEADERS
#undef AT_PER_OPERATOR_HEADERS
#endif

#include <ATen/core/Tensor.h>
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#include <torch/extension.h>

// 测试函数：使用聚合头文件调用CTC
std::tuple<at::Tensor, at::Tensor> test_ctc_with_aggregate_headers(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0,
    bool zero_infinity = false
) {
    // 转换为IntArrayRef
    at::IntArrayRef il(input_lengths.data(), input_lengths.size());
    at::IntArrayRef tl(target_lengths.data(), target_lengths.size());
    
    // 调用PyTorch的CTC实现
    return at::_ctc_loss(log_probs, targets, il, tl, blank, zero_infinity);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("test_ctc", &test_ctc_with_aggregate_headers,
          "Test CTC with aggregate headers");
}
'''
    
    print("生成的测试代码:")
    print("```cpp")
    print(test_code)
    print("```")
    
    return test_code

if __name__ == "__main__":
    # 检查聚合头文件
    check_aggregate_headers()
    
    # 检查编译标志
    check_at_per_operator_headers_flag()
    
    # 测试编译方法
    test_compilation_approach()
    
    # 分析优缺点
    analyze_pros_and_cons()
    
    # 创建测试文件
    test_code = create_test_compilation()
    
    print(f"\n🎯 结论:")
    print("✅ 聚合头文件方法理论上可行")
    print("🔬 需要实际编译测试来验证")
    print("💡 这可能是解决头文件同步问题的有效方案")
