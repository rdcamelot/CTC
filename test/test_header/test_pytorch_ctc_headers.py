#!/usr/bin/env python3
"""
实验：验证 PyTorch 安装中 CTC 相关头文件的存在性
目的：检查 LossCTC.cpp 需要的头文件是否真的存在
"""

import torch
import os
import glob
from pathlib import Path

def check_pytorch_ctc_headers():
    """详细检查 PyTorch 中 CTC 相关的头文件"""
    
    print("🔍 实验：检查 PyTorch CTC 头文件存在性")
    print("=" * 60)
    
    # 获取 PyTorch 安装路径
    torch_path = Path(torch.__file__).parent
    include_path = torch_path / "include"
    aten_ops_path = include_path / "ATen" / "ops"
    
    print(f"📂 PyTorch 安装路径: {torch_path}")
    print(f"📂 Include 路径: {include_path}")
    print(f"📂 ATen/ops 路径: {aten_ops_path}")
    print(f"📂 ATen/ops 存在: {aten_ops_path.exists()}")
    
    # LossCTC.cpp 中需要的头文件列表
    required_headers = [
        "_ctc_loss.h",
        "_ctc_loss_backward.h",
        "_ctc_loss_backward_native.h", 
        "_ctc_loss_native.h",
        "_cudnn_ctc_loss.h",
        "_use_cudnn_ctc_loss.h",
        "ctc_loss_native.h",
        "empty.h",
        "empty_like.h",
        "full_like.h",
        "tensor.h",
        "where.h",
        "zeros.h"
    ]
    
    print(f"\n📋 检查 {len(required_headers)} 个必需的头文件:")
    print("-" * 60)
    
    found_headers = []
    missing_headers = []
    
    for header in required_headers:
        header_path = aten_ops_path / header
        exists = header_path.exists()
        status = "✅" if exists else "❌"
        
        print(f"{status} {header:<35} {'存在' if exists else '缺失'}")
        
        if exists:
            found_headers.append(header)
            # 显示文件大小和修改时间
            stat = header_path.stat()
            size = stat.st_size
            print(f"   📊 大小: {size:,} bytes")
            
            # 读取文件前几行
            try:
                with open(header_path, 'r', encoding='utf-8', errors='ignore') as f:
                    first_lines = [f.readline().strip() for _ in range(3)]
                    if any(first_lines):
                        print(f"   📄 内容预览: {' | '.join(filter(None, first_lines))}")
            except Exception as e:
                print(f"   ⚠️  读取失败: {e}")
        else:
            missing_headers.append(header)
    
    print(f"\n📊 统计结果:")
    print(f"✅ 找到: {len(found_headers)}/{len(required_headers)} 个头文件")
    print(f"❌ 缺失: {len(missing_headers)}/{len(required_headers)} 个头文件")
    
    if missing_headers:
        print(f"\n❌ 缺失的头文件:")
        for header in missing_headers:
            print(f"   • {header}")
    
    # 搜索所有 CTC 相关的头文件
    print(f"\n🔎 搜索所有 CTC 相关头文件:")
    if aten_ops_path.exists():
        ctc_files = list(aten_ops_path.glob("*ctc*"))
        print(f"找到 {len(ctc_files)} 个 CTC 相关文件:")
        for file in sorted(ctc_files):
            print(f"   📄 {file.name}")
    
    return len(missing_headers) == 0, found_headers, missing_headers

def test_compilation_feasibility(all_headers_exist, found_headers, missing_headers):
    """测试编译可行性"""
    
    print(f"\n🧪 编译可行性分析:")
    print("-" * 60)
    
    if all_headers_exist:
        print("✅ 所有必需的头文件都存在！")
        print("✅ LossCTC.cpp 应该可以编译成功")
        print("✅ 不需要手动创建头文件")
        
        # 验证关键函数声明
        print(f"\n🔍 验证关键函数可用性:")
        try:
            # 测试 torch.ops.aten._ctc_loss 是否可用
            log_probs = torch.randn(10, 2, 5, requires_grad=True)
            targets = torch.tensor([[1, 2], [2, 3]], dtype=torch.long)
            input_lengths = torch.tensor([10, 10], dtype=torch.long)
            target_lengths = torch.tensor([2, 2], dtype=torch.long)
            
            result = torch.ops.aten._ctc_loss(log_probs, targets, input_lengths, target_lengths)
            print("✅ torch.ops.aten._ctc_loss 可用")
            print(f"   返回类型: {type(result)}")
            print(f"   返回形状: {[x.shape for x in result]}")
            
        except Exception as e:
            print(f"❌ torch.ops.aten._ctc_loss 不可用: {e}")
    else:
        print("❌ 部分头文件缺失！")
        print("❌ LossCTC.cpp 无法直接编译")
        print("❌ 需要手动创建缺失的头文件或修改代码")
        
        print(f"\n💡 解决方案建议:")
        print("1. 手动创建缺失的头文件")
        print("2. 修改 LossCTC.cpp 以避免使用缺失的头文件")
        print("3. 使用简化的包装器方法")

def advanced_header_analysis():
    """高级头文件分析"""
    
    print(f"\n🔬 高级分析：PyTorch 版本和构建信息")
    print("-" * 60)
    
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 版本: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
    print(f"构建类型: {'Release' if torch.backends.cudnn.enabled else 'Debug'}")
    
    # 检查是否是从源码构建
    torch_path = Path(torch.__file__).parent
    setup_py = torch_path.parent / "setup.py"
    print(f"可能从源码构建: {setup_py.exists()}")
    
    # 检查 C++ 扩展支持
    try:
        from torch.utils import cpp_extension
        print("✅ C++ 扩展支持可用")
        
        # 检查编译器
        try:
            include_paths = cpp_extension.include_paths()
            print(f"✅ Include 路径: {len(include_paths)} 个")
            for path in include_paths[:3]:  # 只显示前3个
                print(f"   📂 {path}")
        except Exception as e:
            print(f"❌ Include 路径获取失败: {e}")
            
    except ImportError:
        print("❌ C++ 扩展支持不可用")

if __name__ == "__main__":
    # 执行检查
    all_exist, found, missing = check_pytorch_ctc_headers()
    
    # 分析编译可行性
    test_compilation_feasibility(all_exist, found, missing)
    
    # 高级分析
    advanced_header_analysis()
    
    print(f"\n🎯 实验结论:")
    if all_exist:
        print("✅ PyTorch 安装包含所有必需的 CTC 头文件")
        print("✅ LossCTC.cpp 理论上可以直接编译")
    else:
        print("❌ PyTorch 安装缺少部分 CTC 头文件")
        print("❌ 需要额外的解决方案来编译 LossCTC.cpp")
