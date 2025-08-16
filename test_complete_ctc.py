"""
完整 CTC Loss 测试脚本
测试手写的前向和后向算法实现
"""

import torch
import ctc_ext
import numpy as np
import argparse
import json
import sys

def test_basic_ctc():
    """基础 CTC 测试"""
    print("🔥 测试基础 CTC Loss 计算...")
    
    # 设置随机种子
    torch.manual_seed(42)
    
    # 创建测试数据
    T, N, C = 5, 2, 4  # 时间步=5, 批次=2, 类别=4
    S = 3              # 最大目标长度
    
    # 创建对数概率 [T, N, C]
    log_probs = torch.randn(T, N, C, requires_grad=True)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    # Retain grad for non-leaf tensor after softmax
    log_probs.retain_grad()
    
    # 创建目标序列 [N, S]
    targets = torch.tensor([
        [1, 2, 3],  # 第一个样本：序列 [1, 2, 3]
        [1, 1, 0]   # 第二个样本：序列 [1, 1]（0 是填充）
    ], dtype=torch.long)
    
    # 创建长度信息
    input_lengths = torch.tensor([5, 4], dtype=torch.long)   # 实际输入长度
    target_lengths = torch.tensor([3, 2], dtype=torch.long)  # 实际目标长度
    
    # 空白标签
    blank = 0
    
    print(f"📊 输入形状: log_probs={log_probs.shape}, targets={targets.shape}")
    print(f"📏 长度信息: input_lengths={input_lengths}, target_lengths={target_lengths}")
    
    # 使用我们的手写实现
    print("\n🚀 调用手写 CTC Loss...")
    custom_loss = ctc_ext.ctc_loss(
        log_probs=log_probs,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=blank,
        time_major=True
    )
    
    print(f"✅ 自定义 CTC Loss: {custom_loss}")
    print(f"📈 损失值: {custom_loss.mean().item():.6f}")
    
    # 测试反向传播
    print("\n🔄 测试反向传播...")
    loss_sum = custom_loss.sum()
    loss_sum.backward()
    
    print(f"✅ 梯度计算成功!")
    if log_probs.grad is not None:
        print(f"📊 梯度统计: mean={log_probs.grad.mean().item():.6f}, std={log_probs.grad.std().item():.6f}")
        print(f"🔍 梯度范围: [{log_probs.grad.min().item():.6f}, {log_probs.grad.max().item():.6f}]")
    else:
        print("⚠️ 梯度为 None，可能是图形计算问题")
    
    return custom_loss

def test_with_pytorch_comparison():
    """与 PyTorch 内置实现对比"""
    print("\n🔍 与 PyTorch 内置 CTC Loss 对比...")
    
    torch.manual_seed(42)
    
    # 创建相同的测试数据，使用单样本 N=1 以匹配 targets 的形状
    T, N, C = 4, 1, 9
    log_probs = torch.randn(T, N, C, requires_grad=True)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    
    targets = torch.tensor([[1, 2]], dtype=torch.long)  # 1D targets for N=1
    input_lengths = torch.tensor([4] * N, dtype=torch.long)
    target_lengths = torch.tensor([2] * N, dtype=torch.long)
    blank = 0
    
    # 使用我们的实现
    log_probs_custom = log_probs.clone().detach().requires_grad_(True)
    custom_loss = ctc_ext.ctc_loss(
        log_probs=log_probs_custom,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=blank,
        time_major=True
    )
    
    # 使用 PyTorch 内置实现
    log_probs_pytorch = log_probs.clone().detach().requires_grad_(True)
    targets_1d = targets[0][:target_lengths[0]]  # PyTorch 需要一维目标
    pytorch_loss = torch.nn.functional.ctc_loss(
        log_probs=log_probs_pytorch,
        targets=targets_1d,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=blank,
        reduction='none'
    )
    
    print(f"🔥 自定义实现损失: {custom_loss.item():.6f}")
    print(f"🐍 PyTorch 实现损失: {pytorch_loss.item():.6f}")
    print(f"📊 差异: {abs(custom_loss.item() - pytorch_loss.item()):.8f}")
    
    # 测试梯度
    custom_loss.backward()
    pytorch_loss.backward()
    
    grad_diff = torch.abs(log_probs_custom.grad - log_probs_pytorch.grad)
    print(f"🔍 梯度差异 (最大): {grad_diff.max().item():.8f}")
    print(f"🔍 梯度差异 (平均): {grad_diff.mean().item():.8f}")
    
    return custom_loss, pytorch_loss

def test_edge_cases():
    """测试边界情况"""
    print("\n🧪 测试边界情况...")
    
    # 测试1：空目标序列
    print("1️⃣ 测试空目标序列...")
    log_probs = torch.randn(3, 1, 2, requires_grad=True)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    targets = torch.zeros(1, 1, dtype=torch.long)
    input_lengths = torch.tensor([3], dtype=torch.long)
    target_lengths = torch.tensor([0], dtype=torch.long)  # 空目标
    
    try:
        loss = ctc_ext.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0)
        print(f"✅ 空目标损失: {loss.item():.6f}")
    except Exception as e:
        print(f"❌ 空目标测试失败: {e}")
    
    # 测试2：单字符目标
    print("2️⃣ 测试单字符目标...")
    targets = torch.tensor([[1]], dtype=torch.long)
    target_lengths = torch.tensor([1], dtype=torch.long)
    
    try:
        loss = ctc_ext.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0)
        print(f"✅ 单字符损失: {loss.item():.6f}")
    except Exception as e:
        print(f"❌ 单字符测试失败: {e}")

def test_version():
    """测试版本信息"""
    print(f"\n📦 扩展版本: {ctc_ext.version()}")

def test_custom_ctc(T, N, C, S, targets, blank=0, time_major=True):
    """自定义输入测试，用于快速验证指定参数的 CTCLoss"""
    print(f"⚙️ 自定义测试: T={T}, N={N}, C={C}, S={S}")
    print(f"    targets: {targets.tolist()}")
    # 构造对数概率
    log_probs = torch.randn(T, N, C, requires_grad=True)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    log_probs.retain_grad()
    # 长度信息
    input_lengths = torch.full((N,), T, dtype=torch.long)
    target_lengths = torch.tensor([len(row) for row in targets.tolist()], dtype=torch.long)
    # 调用扩展
    custom_loss = ctc_ext.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank, time_major)
    print(f"    自定义实现损失: {custom_loss.tolist()}")
    try:
        custom_loss.sum().backward()
        grad_stats = (log_probs.grad.mean().item(), log_probs.grad.std().item(), log_probs.grad.min().item(), log_probs.grad.max().item())
        print(f"    梯度统计: mean={grad_stats[0]:.6f}, std={grad_stats[1]:.6f}, range=[{grad_stats[2]:.6f}, {grad_stats[3]:.6f}]")
    except Exception as e:
        print(f"    反向传播失败: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--custom', action='store_true', help='执行自定义参数测试')
    parser.add_argument('--T', type=int, help='时间步长度')
    parser.add_argument('--N', type=int, help='批次大小')
    parser.add_argument('--C', type=int, help='类别数')
    parser.add_argument('--S', type=int, help='目标长度')
    parser.add_argument('--targets', type=str, help='JSON格式的targets列表')
    args = parser.parse_args()
    if args.custom:
        if None in (args.T, args.N, args.C, args.S, args.targets):
            print('请同时指定 --T --N --C --S --targets')
            sys.exit(1)
        tgt = torch.tensor(json.loads(args.targets), dtype=torch.long)
        test_custom_ctc(args.T, args.N, args.C, args.S, tgt)
        sys.exit(0)

    print("🎯 完整 CTC Loss 实现测试")
    print("=" * 50)
    
    # 基础测试
    test_basic_ctc()
    
    # 对比测试
    test_with_pytorch_comparison()
    
    # 边界测试
    test_edge_cases()
    
    # 版本信息
    test_version()
    
    print("\n🎉 所有测试完成!")
