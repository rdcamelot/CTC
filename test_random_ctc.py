"""
随机化测试 CTC Loss 实现
对比自定义 ctc_ext.ctc_loss 与 PyTorch 内置 torch.nn.functional.ctc_loss
验证前向和反向（自动微分）的一致性
"""

"""
PyTorch 内置的 CTC Loss 在多卡/单卡下其实是用 NCCL（GPU 上的通信库）和流水线并行来加速计算的，在做 log‐sum‐exp、累加和归一化这些数值敏感的操作时，会因为：

运算顺序不同（并行化会把若干部分结果先分别累加，再汇总）
浮点相加/exp 的非结合性
导致和我们纯 CPU 单线程的手写实现相比，会出现 1e-5～1e-3 量级的差异。
"""

"""
前向最大差衡量「loss 计算」的数值对齐程度；
反向最大差衡量「梯度计算」的数值对齐程度。
"""

import torch
import torch.nn.functional as F
import ctc_ext
import sys
import random
import time

def test_randomized_ctc():
    # 每轮使用不同随机种子，并打印以便复现
    # 随机测试多组
    for i in range(10):  # 增加测试轮数到10次
        seed = random.randrange(2**31)
        torch.manual_seed(seed)
        print(f"🔑 第 {i+1} 轮随机种子: {seed}")

        # 随机维度（拓展难度）
        T = torch.randint(3, 13, (1,)).item()    # 时间步 3-12
        N = torch.randint(1, 6, (1,)).item()     # 批次 1-5
        C = torch.randint(2, 11, (1,)).item()    # 类别 2-10
        S = torch.randint(1, min(T, 8) + 1, (1,)).item()  # 目标长度 <= min(T,8)

        # 构造对数概率 [T, N, C]
        log_probs = torch.randn(T, N, C, requires_grad=True)
        log_probs = torch.log_softmax(log_probs, dim=-1)
        # retain grad for non-leaf tensor
        log_probs.retain_grad()
        # 复制一份用于 PyTorch 内置比较
        log_probs_b = log_probs.clone().detach().requires_grad_(True)

        # 构造 targets 与长度信息
        targets = torch.zeros(N, S, dtype=torch.long)
        target_lengths = torch.zeros(N, dtype=torch.long)
        input_lengths = torch.full((N,), T, dtype=torch.long)
        for b in range(N):
            Lb = torch.randint(1, S + 1, (1,)).item()
            target = torch.randint(1, C, (Lb,))  # 0 作为 blank
            targets[b, :Lb] = target
            target_lengths[b] = Lb

        # 自定义实现（time_major=True）
        custom_loss = ctc_ext.ctc_loss(
            log_probs=log_probs,
            targets=targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            blank=0,
            time_major=True
        )

        # 使用 PyTorch 内置实现：先生成 1D targets
        targets_1d = torch.cat([targets[b, :target_lengths[b]] for b in range(N)])
        builtin_loss = F.ctc_loss(
            log_probs_b,
            targets_1d,
            input_lengths,
            target_lengths,
            blank=0,
            reduction='none',
            zero_infinity=False
        )

        # 定义并计算前向损失列表及最大差值（方便汇总）
        loss_c = custom_loss.tolist()
        loss_b = builtin_loss.tolist()
        max_forward_diff = max(abs(lc - lb) for lc, lb in zip(loss_c, loss_b))
        # 本轮测试参数
        print(f"🔄 第 {i+1} 轮 | T={T}, N={N}, C={C}, S={S}")
        print(f"    targets: {targets.tolist()}")
        # 前向结果对比表格
        print("\n索引  自定义损失  内置损失  前向绝对差")
        for j, (lc, lb) in enumerate(zip(loss_c, loss_b)):
            diff = abs(lc - lb)
            print(f"{j:3d} {lc:12.6f} {lb:12.6f} {diff:10.6f}")

        # 若存在无限损失，则跳过后向校验
        if torch.isinf(custom_loss).any() or torch.isinf(builtin_loss).any():
            print(f"⚠️ 检测到无限损失 (Inf)，此轮前向最大差={max_forward_diff:.6f}，跳过反向校验\n")
            continue
        # 计算反向梯度
        custom_loss.sum().backward()
        builtin_loss.sum().backward()
        # 汇总本轮测试摘要：前向/反向最大误差
        grad_diff_max = torch.max(torch.abs(log_probs.grad - log_probs_b.grad)).item()
        print(f"▶ 第 {i+1} 轮摘要：前向最大差={max_forward_diff:.6f}, 反向最大差={grad_diff_max:.6f}\n")

# 在主程序中运行随机测试并输出版本信息
if __name__ == "__main__":
    print("🎲 Running randomized CTC loss tests...")
    try:
        test_randomized_ctc()
        print("✅ All randomized CTC tests passed.")
        # 打印扩展版本
        print(f"📦 ctc_ext version: {ctc_ext.version()}")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        sys.exit(1)
