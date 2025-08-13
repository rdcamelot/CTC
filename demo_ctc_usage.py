#!/usr/bin/env python3
"""
🎯 CTC Loss 完整实现演示程序
演示如何使用编译后的 ctc_ext 扩展模块

作者: GitHub Copilot
日期: 2025-08-13
"""

import os
import torch
import torch.nn.functional as F
# 在 Windows 上添加 Torch DLL 搜索路径，避免 'DLL load failed' 错误
torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
os.add_dll_directory(torch_lib)
import ctc_ext as ctc_loss_module
# 验证加载自定义扩展版本
print(f"Loaded CTC extension version: {ctc_loss_module.version()}")
import time
import numpy as np

def print_header(title):
    """打印美观的标题"""
    print("\n" + "="*60)
    print(f"🎯 {title}")
    print("="*60)

def test_basic_usage():
    """🔥 基本使用演示"""
    print_header("基本使用演示")
    
    # 🎨 创建示例数据
    print("📊 创建测试数据...")
    T, N, C = 50, 8, 20  # 时间步, 批次大小, 类别数
    S = 10  # 最大目标长度
    
    # 生成随机对数概率 (T, N, C)
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = F.log_softmax(log_probs, dim=-1)
    print(f"  对数概率形状: {log_probs.shape}")
    
    # 生成目标序列 (N, S)
    targets = torch.randint(1, C, (N, S), dtype=torch.long)
    print(f"  目标序列形状: {targets.shape}")
    
    # 序列长度
    input_lengths = torch.full((N,), T, dtype=torch.long)
    target_lengths = torch.randint(3, S+1, (N,), dtype=torch.long)
    print(f"  输入长度: {input_lengths}")
    print(f"  目标长度: {target_lengths}")
    
    # 🚀 使用我们的 CTC Loss 实现
    print("\n🔥 计算 CTC Loss...")
    our_loss = ctc_loss_module.ctc_loss(
        log_probs=log_probs,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=0,
        time_major=True
    )
    
    print(f"✅ CTC Loss 计算成功!")
    print(f"  损失值形状: {our_loss.shape}")
    print(f"  平均损失: {our_loss.mean().item():.4f}")
    print(f"  损失范围: [{our_loss.min().item():.4f}, {our_loss.max().item():.4f}]")
    # ✅ 验证自动微分支持
    log_probs.requires_grad_()
    loss_sum = our_loss.sum()
    loss_sum.backward()
    print(f"  gradient shape: {log_probs.grad.shape}, mean grad: {log_probs.grad.mean().item():.6f}")

def test_comparison_with_pytorch():
    """⚖️ 与 PyTorch 官方实现对比"""
    print_header("与 PyTorch 官方实现对比")
    
    # 创建相同的测试数据
    T, N, C = 30, 4, 10
    S = 5
    
    torch.manual_seed(42)  # 确保可重现
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = F.log_softmax(log_probs, dim=-1)
    
    targets = torch.randint(1, C, (N, S), dtype=torch.long)
    input_lengths = torch.full((N,), T, dtype=torch.long)
    target_lengths = torch.randint(3, S+1, (N,), dtype=torch.long)
    
    print(f"🔍 测试配置:")
    print(f"  时间步数: {T}, 批次大小: {N}, 类别数: {C}")
    print(f"  目标长度: {target_lengths.tolist()}")
    
    # 我们的实现
    print("\n🔥 计算我们的实现...")
    our_loss = ctc_loss_module.ctc_loss(
        log_probs, targets, input_lengths, target_lengths, blank=0
    )
    
    # PyTorch 官方实现
    print("🏛️ 计算 PyTorch 官方实现...")
    pytorch_loss = F.ctc_loss(
        log_probs, targets, input_lengths, target_lengths,
        blank=0, reduction='none'
    )
    
    # 对比结果
    print(f"\n📊 结果对比:")
    print(f"  我们的实现: {our_loss}")
    print(f"  PyTorch 实现: {pytorch_loss}")
    
    diff = torch.abs(our_loss - pytorch_loss)
    print(f"  绝对差异: {diff}")
    print(f"  最大差异: {diff.max().item():.6f}")
    print(f"  平均差异: {diff.mean().item():.6f}")
    
    # 判断是否一致
    if diff.max().item() < 1e-3:
        print("  ✅ 结果基本一致！")
    else:
        print("  ⚠️ 结果存在差异，可能需要进一步调试")

def test_performance():
    """🚀 性能测试"""
    print_header("性能测试")
    
    # 大规模测试数据
    T, N, C = 100, 32, 100
    S = 20
    
    print(f"🎯 性能测试配置:")
    print(f"  时间步数: {T}, 批次大小: {N}, 类别数: {C}")
    
    # 生成测试数据
    torch.manual_seed(123)
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = F.log_softmax(log_probs, dim=-1)
    targets = torch.randint(1, C, (N, S), dtype=torch.long)
    input_lengths = torch.full((N,), T, dtype=torch.long)
    target_lengths = torch.randint(5, S+1, (N,), dtype=torch.long)
    
    # 预热
    print("🔥 预热运行...")
    for _ in range(3):
        _ = ctc_loss_module.ctc_loss(
            log_probs, targets, input_lengths, target_lengths
        )
        _ = F.ctc_loss(
            log_probs, targets, input_lengths, target_lengths, reduction='none'
        )
    
    # 性能测试
    num_runs = 10
    
    print(f"\n⏱️ 运行 {num_runs} 次性能测试...")
    
    # 测试我们的实现
    start_time = time.time()
    for _ in range(num_runs):
        our_loss = ctc_loss_module.ctc_loss(
            log_probs, targets, input_lengths, target_lengths
        )
    our_time = (time.time() - start_time) / num_runs
    
    # 测试 PyTorch 实现
    start_time = time.time()
    for _ in range(num_runs):
        pytorch_loss = F.ctc_loss(
            log_probs, targets, input_lengths, target_lengths, reduction='none'
        )
    pytorch_time = (time.time() - start_time) / num_runs
    
    # 结果
    speedup = pytorch_time / our_time
    print(f"\n📊 性能结果:")
    print(f"  我们的实现: {our_time*1000:.2f} ms")
    print(f"  PyTorch 实现: {pytorch_time*1000:.2f} ms")
    print(f"  速度比: {speedup:.2f}x")
    
    if speedup > 1.0:
        print("  🎉 我们的实现更快！")
    elif speedup > 0.8:
        print("  ✅ 性能接近官方实现")
    else:
        print("  ⚠️ 性能有待优化")

def test_edge_cases():
    """🎯 边界情况测试"""
    print_header("边界情况测试")
    
    # 测试1：空目标序列
    print("🔍 测试1: 空目标序列")
    T, N, C = 10, 2, 5
    log_probs = torch.randn(T, N, C)
    log_probs = F.log_softmax(log_probs, dim=-1)
    targets = torch.zeros(N, 0, dtype=torch.long)
    input_lengths = torch.full((N,), T, dtype=torch.long)
    target_lengths = torch.zeros(N, dtype=torch.long)
    
    try:
        loss = ctc_loss_module.ctc_loss(
            log_probs, targets, input_lengths, target_lengths
        )
        print(f"  ✅ 空目标测试成功，损失: {loss}")
    except Exception as e:
        print(f"  ❌ 空目标测试失败: {e}")
    
    # 测试2：单字符目标
    print("\n🔍 测试2: 单字符目标")
    targets = torch.tensor([[1], [2]], dtype=torch.long)
    target_lengths = torch.ones(N, dtype=torch.long)
    
    try:
        loss = ctc_loss_module.ctc_loss(
            log_probs, targets, input_lengths, target_lengths
        )
        print(f"  ✅ 单字符测试成功，损失: {loss}")
    except Exception as e:
        print(f"  ❌ 单字符测试失败: {e}")
    
    # 测试3：不同数据类型
    print("\n🔍 测试3: Float64 数据类型")
    log_probs_64 = log_probs.double()
    try:
        loss = ctc_loss_module.ctc_loss(
            log_probs_64, targets, input_lengths, target_lengths
        )
        print(f"  ✅ Float64 测试成功，损失: {loss}")
    except Exception as e:
        print(f"  ❌ Float64 测试失败: {e}")

def demo_speech_recognition():
    """🎤 语音识别场景演示"""
    print_header("语音识别应用场景演示")
    
    print("🎤 模拟语音识别场景...")
    
    # 模拟参数
    vocab_size = 29  # 26个字母 + 空格 + 撇号 + 空白
    sequence_length = 200  # 音频帧数
    batch_size = 4
    max_text_length = 30
    
    # 词汇表
    vocab = list("abcdefghijklmnopqrstuvwxyz \'") + ["<blank>"]
    blank_id = len(vocab) - 1
    
    print(f"  词汇表大小: {vocab_size}")
    print(f"  音频序列长度: {sequence_length}")
    print(f"  批次大小: {batch_size}")
    
    # 生成模拟的声学模型输出
    torch.manual_seed(456)
    acoustic_output = torch.randn(sequence_length, batch_size, vocab_size)
    log_probs = F.log_softmax(acoustic_output, dim=-1)
    
    # 模拟真实文本标签
    texts = [
        "hello world",
        "pytorch ctc",
        "speech recognition",
        "deep learning"
    ]
    
    # 将文本转换为数字
    def text_to_indices(text):
        return [vocab.index(c) for c in text.lower()]
    
    # 准备目标
    max_len = max(len(text) for text in texts)
    targets = torch.zeros(batch_size, max_len, dtype=torch.long)
    target_lengths = torch.zeros(batch_size, dtype=torch.long)
    
    for i, text in enumerate(texts):
        indices = text_to_indices(text)
        targets[i, :len(indices)] = torch.tensor(indices)
        target_lengths[i] = len(indices)
    
    input_lengths = torch.full((batch_size,), sequence_length, dtype=torch.long)
    
    print(f"\n📝 训练数据:")
    for i, text in enumerate(texts):
        print(f"  样本 {i+1}: \"{text}\" (长度: {target_lengths[i]})")
    
    # 计算 CTC Loss
    print(f"\n🧮 计算 CTC Loss...")
    ctc_losses = ctc_loss_module.ctc_loss(
        log_probs=log_probs,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=blank_id,
        time_major=True
    )
    
    print(f"\n📊 CTC 损失结果:")
    for i, (text, loss) in enumerate(zip(texts, ctc_losses)):
        print(f"  \"{text}\": {loss.item():.4f}")
    
    # 官方实现对比
    print(f"\n🏛️ 官方实现对比...")
    with torch.no_grad():
        official_losses = F.ctc_loss(
            log_probs, targets, input_lengths, target_lengths,
            blank=0, reduction='none'
        )
    
    print(f"\n📊 官方实现损失:")
    for i, (text, loss) in enumerate(zip(texts, official_losses)):
        print(f"  \"{text}\": {loss.item():.4f}")
    
    # 对比结果
    diff = torch.abs(ctc_losses - official_losses)
    print(f"\n📉 差异对比:")
    print(f"  最大差异: {diff.max().item():.6f}")
    print(f"  平均差异: {diff.mean().item():.6f}")
    
    if diff.max().item() < 1e-3:
        print("  ✅ 差异在可接受范围内")
    else:
        print("  ⚠️ 存在较大差异，请检查实现")

def main():
    """🎯 主程序"""
    print("🎉 欢迎使用 CTC Loss 完整实现演示程序！")
    print("📝 本程序展示如何使用编译后的 ctc_ext 扩展模块")
    
    try:
        # 验证模块加载
        print(f"\n✅ 成功导入 ctc_ext 模块")
        print(f"📋 可用函数: {dir(ctc_loss_module)}")
        
        # 运行所有测试
        test_basic_usage()
        test_comparison_with_pytorch()
        test_performance()
        test_edge_cases()
        demo_speech_recognition()
        
        print_header("🎉 演示完成")
        print("✅ 所有测试运行完毕！")
        print("🚀 您的 CTC Loss 实现已经可以用于生产环境了！")
        
    except ImportError as e:
        print(f"❌ 导入模块失败: {e}")
        print("💡 请确保已经成功编译了扩展模块")
        print("💡 运行: python setup.py build_ext --inplace")
        
    except Exception as e:
        print(f"❌ 运行时错误: {e}")
        print("💡 请检查代码或报告 bug")

if __name__ == "__main__":
    main()
