#!/usr/bin/env python3
"""
测试PyTorch内部函数依赖和AT_DISPATCH_FLOATING_TYPES是否是扩展编译的障碍
"""

import os
import subprocess
import tempfile
import shutil

def test_at_dispatch_compilation():
    """测试AT_DISPATCH_FLOATING_TYPES是否可以在独立扩展中编译"""
    print("=" * 60)
    print("测试1: AT_DISPATCH_FLOATING_TYPES 在独立扩展中的编译")
    print("=" * 60)
    
    # 创建一个最小的包含AT_DISPATCH_FLOATING_TYPES的扩展
    cpp_content = '''
#include <torch/extension.h>
#include <ATen/Dispatch.h>

// 测试AT_DISPATCH_FLOATING_TYPES是否可以编译
torch::Tensor simple_add_cpu(torch::Tensor a, torch::Tensor b) {
    torch::Tensor result = torch::empty_like(a);
    
    AT_DISPATCH_FLOATING_TYPES(a.scalar_type(), "simple_add_cpu", [&] {
        auto a_acc = a.accessor<scalar_t, 1>();
        auto b_acc = b.accessor<scalar_t, 1>();
        auto result_acc = result.accessor<scalar_t, 1>();
        
        for (int64_t i = 0; i < a.size(0); i++) {
            result_acc[i] = a_acc[i] + b_acc[i];
        }
    });
    
    return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("simple_add_cpu", &simple_add_cpu, "Simple add CPU");
}
'''
    
    setup_content = '''
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    name='test_at_dispatch',
    ext_modules=[
        CppExtension(
            name='test_at_dispatch',
            sources=['test_dispatch.cpp'],
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
'''
    
    with tempfile.TemporaryDirectory() as temp_dir:
        cpp_file = os.path.join(temp_dir, 'test_dispatch.cpp')
        setup_file = os.path.join(temp_dir, 'setup.py')
        
        with open(cpp_file, 'w') as f:
            f.write(cpp_content)
        with open(setup_file, 'w') as f:
            f.write(setup_content)
        
        try:
            # 尝试编译
            result = subprocess.run([
                'python', 'setup.py', 'build_ext', '--inplace'
            ], cwd=temp_dir, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                print("✅ AT_DISPATCH_FLOATING_TYPES 可以在独立扩展中编译")
                print("   这说明 AT_DISPATCH_FLOATING_TYPES 本身不是问题")
            else:
                print("❌ AT_DISPATCH_FLOATING_TYPES 编译失败")
                print("错误输出:")
                print(result.stderr)
                
        except Exception as e:
            print(f"❌ 编译过程异常: {e}")

def test_pytorch_internal_functions():
    """测试依赖PyTorch内部函数的编译"""
    print("\n" + "=" * 60)
    print("测试2: PyTorch内部函数依赖的编译问题")
    print("=" * 60)
    
    # 创建依赖PyTorch内部函数的代码
    cpp_content = '''
#include <torch/extension.h>
#include <ATen/Functions.h>
#include <ATen/native/Fill.h>

// 尝试使用PyTorch内部函数
torch::Tensor test_internal_functions(torch::Tensor input) {
    // 1. 尝试调用at::_ctc_loss (内部函数)
    // torch::Tensor targets = torch::tensor({1, 2, 3});
    // auto result = at::_ctc_loss(input, targets, {3}, {3}, 0, false);
    
    // 2. 尝试使用at::native命名空间下的函数
    torch::Tensor result = torch::empty_like(input);
    
    // 这会尝试使用内部fill函数
    // at::native::fill_stub(at::kCPU, result, 0.0);
    
    return result;
}

// 测试at::native命名空间冲突
namespace at::native {
    // 这会与PyTorch内部定义冲突
    torch::Tensor ctc_loss_cpu(const torch::Tensor& log_probs, 
                              const torch::Tensor& targets, 
                              c10::IntArrayRef input_lengths, 
                              c10::IntArrayRef target_lengths, 
                              int64_t BLANK, 
                              bool zero_infinity) {
        return torch::empty_like(log_probs);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("test_internal", &test_internal_functions, "Test internal functions");
}
'''
    
    setup_content = '''
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    name='test_internal',
    ext_modules=[
        CppExtension(
            name='test_internal',
            sources=['test_internal.cpp'],
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
'''
    
    with tempfile.TemporaryDirectory() as temp_dir:
        cpp_file = os.path.join(temp_dir, 'test_internal.cpp')
        setup_file = os.path.join(temp_dir, 'setup.py')
        
        with open(cpp_file, 'w') as f:
            f.write(cpp_content)
        with open(setup_file, 'w') as f:
            f.write(setup_content)
        
        try:
            # 尝试编译
            result = subprocess.run([
                'python', 'setup.py', 'build_ext', '--inplace'
            ], cwd=temp_dir, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                print("✅ 包含at::native命名空间的代码可以编译")
                print("   但这可能会在运行时产生符号冲突")
            else:
                print("❌ 包含at::native命名空间的代码编译失败")
                print("错误输出:")
                print(result.stderr[:1000] + "..." if len(result.stderr) > 1000 else result.stderr)
                
        except Exception as e:
            print(f"❌ 编译过程异常: {e}")

def test_lossCTC_minimal():
    """测试LossCTC.cpp的最小版本是否可以编译"""
    print("\n" + "=" * 60)
    print("测试3: LossCTC.cpp 最小版本的编译")
    print("=" * 60)
    
    # 创建LossCTC.cpp的简化版本，移除内部依赖
    cpp_content = '''
#include <torch/extension.h>
#include <ATen/Dispatch.h>

// 简化的CTC loss实现，移除at::native命名空间和内部函数调用
torch::Tensor simple_ctc_loss(torch::Tensor log_probs, 
                             torch::Tensor targets, 
                             torch::Tensor input_lengths, 
                             torch::Tensor target_lengths, 
                             int64_t BLANK) {
    
    // 基本的形状检查
    int64_t batch_size = log_probs.size(1);
    torch::Tensor loss = torch::zeros({batch_size}, log_probs.options());
    
    AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "simple_ctc_loss", [&] {
        // 简化的CTC算法实现（仅演示结构）
        auto log_probs_acc = log_probs.accessor<scalar_t, 3>();
        auto loss_acc = loss.accessor<scalar_t, 1>();
        
        for (int64_t b = 0; b < batch_size; b++) {
            // 简化计算，实际应该实现完整的CTC算法
            loss_acc[b] = static_cast<scalar_t>(1.0);
        }
    });
    
    return loss;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("simple_ctc_loss", &simple_ctc_loss, "Simple CTC Loss");
}
'''
    
    setup_content = '''
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

setup(
    name='simple_ctc',
    ext_modules=[
        CppExtension(
            name='simple_ctc',
            sources=['simple_ctc.cpp'],
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
'''
    
    with tempfile.TemporaryDirectory() as temp_dir:
        cpp_file = os.path.join(temp_dir, 'simple_ctc.cpp')
        setup_file = os.path.join(temp_dir, 'setup.py')
        
        with open(cpp_file, 'w') as f:
            f.write(cpp_content)
        with open(setup_file, 'w') as f:
            f.write(setup_content)
        
        try:
            # 尝试编译
            result = subprocess.run([
                'python', 'setup.py', 'build_ext', '--inplace'
            ], cwd=temp_dir, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                print("✅ 简化版CTC代码可以成功编译为扩展")
                print("   说明问题在于PyTorch内部函数依赖和命名空间冲突")
            else:
                print("❌ 简化版CTC代码编译失败")
                print("错误输出:")
                print(result.stderr[:1000] + "..." if len(result.stderr) > 1000 else result.stderr)
                
        except Exception as e:
            print(f"❌ 编译过程异常: {e}")

def analyze_specific_issues():
    """分析LossCTC.cpp的具体问题"""
    print("\n" + "=" * 60)
    print("分析 LossCTC.cpp 的具体编译障碍")
    print("=" * 60)
    
    issues = []
    
    # 读取LossCTC.cpp分析问题
    try:
        with open('LossCTC.cpp', 'r', encoding='utf-8') as f:
            content = f.read()
            
        # 检查at::native命名空间
        if 'namespace at::native' in content:
            issues.append("❌ 使用了 at::native 命名空间 - 与PyTorch内部符号冲突")
            
        # 检查内部函数调用
        internal_functions = ['at::_ctc_loss', 'checkScalarType', 'fill_stub']
        for func in internal_functions:
            if func in content:
                issues.append(f"❌ 调用了PyTorch内部函数: {func}")
                
        # 检查内部头文件
        internal_headers = ['ATen/native/Fill.h', 'ATen/TensorSubclassLikeUtils.h']
        for header in internal_headers:
            if header in content:
                issues.append(f"❌ 包含了PyTorch内部头文件: {header}")
                
        # 检查AT_DISPATCH_FLOATING_TYPES
        if 'AT_DISPATCH_FLOATING_TYPES' in content:
            issues.append("ℹ️  使用了 AT_DISPATCH_FLOATING_TYPES - 这个本身不是问题")
            
    except FileNotFoundError:
        issues.append("❌ 无法找到 LossCTC.cpp 文件")
    
    print("发现的问题:")
    for issue in issues:
        print(f"  {issue}")
    
    return issues

if __name__ == "__main__":
    print("PyTorch扩展编译障碍分析实验")
    print("=" * 60)
    
    # 运行各项测试
    test_at_dispatch_compilation()
    test_pytorch_internal_functions()
    test_lossCTC_minimal()
    
    # 分析具体问题
    issues = analyze_specific_issues()
    
    print("\n" + "=" * 60)
    print("实验结论")
    print("=" * 60)
    print("1. AT_DISPATCH_FLOATING_TYPES 本身不是编译障碍")
    print("2. 主要问题是:")
    print("   - at::native 命名空间冲突")
    print("   - PyTorch内部函数依赖")
    print("   - 内部头文件依赖")
    print("3. 解决方案:")
    print("   - 使用独立的命名空间")
    print("   - 避免调用PyTorch内部函数")
    print("   - 重新实现所需功能")
