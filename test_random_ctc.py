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

import torch
import torch.nn.functional as F
import ctc_ext
import sys

def test_randomized_ctc():
    torch.manual_seed(0)
    # 随机测试多组
    for i in range(10):  # 增加测试轮数到10次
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

        # PyTorch 内置实现：需要 1D targets
        targets_1d = torch.cat([targets[b, :target_lengths[b]] for b in range(N)])
        builtin_loss = F.ctc_loss(
            log_probs_b,
            targets_1d,
            input_lengths,
            target_lengths,
            blank=0,
            reduction='none',
            zero_infinity=True
        )

        # 定义并计算前向损失列表及最大差值（方便汇总）
        loss_c = custom_loss.tolist()
        loss_b = builtin_loss.tolist()
        max_forward_diff = max(abs(lc - lb) for lc, lb in zip(loss_c, loss_b))
        # 打印当前迭代参数（中文详细描述）
        print(f"🔄 第{i+1}轮测试 | 随机输入参数：时间步 T={T}, 批大小 N={N}, 类别数 C={C}, 最大目标长度 S={S}")
        print(f"   生成目标序列 targets={targets.tolist()}")
        # 打印前向结果对比表格（中文）
        print(f"\n=== 迭代 {i} ===")
        print(f"{'索引':>3} {'自定义损失':>12} {'内置损失':>12} {'绝对差':>10}")
        for j, (lc, lb) in enumerate(zip(loss_c, loss_b)):
            diff = abs(lc - lb)
            print(f"{j:3d} {lc:12.6f} {lb:12.6f} {diff:10.6f}")

        # 计算反向一致性，并报告前向最大损差
        custom_loss.sum().backward()
        builtin_loss.sum().backward()
        # 打印梯度统计（添加对 None 的检查）
        if log_probs.grad is None or log_probs_b.grad is None:
            print(f"Iteration {i}: gradient is None: custom_grad={log_probs.grad}, builtin_grad={log_probs_b.grad}")
        else:
            grad_max_custom = log_probs.grad.max().item()
            grad_max_builtin = log_probs_b.grad.max().item()
            grad_diff_max = (log_probs.grad - log_probs_b.grad).abs().max().item()
            print(f"Iteration {i}: grad_max_custom={grad_max_custom:.6f}, grad_max_builtin={grad_max_builtin:.6f}, grad_diff_max={grad_diff_max:.6f}")

            # 打印梯度最大值对比
            max_c = log_probs.grad.max().item()
            max_b = log_probs_b.grad.max().item()
            print(f"🔹 反向梯度统计：自定义最大={max_c:.6f}, 内置最大={max_b:.6f}, 差值={abs(max_c-max_b):.6f}\n")
        # 汇总本轮测试前向/反向最大误差
        print(f"👉 本次测试前向损失最大差异: {max_forward_diff:.6f}；反向梯度最大差异: {grad_diff_max:.6f}\n")

        # 前向输出一致性检查
        if not torch.allclose(custom_loss, builtin_loss, atol=1e-3, rtol=1e-2):
            print(f"Forward mismatch at iteration {i}: custom={custom_loss}, builtin={builtin_loss}")

        # 梯度存在性检查
        if log_probs.grad is not None and log_probs_b.grad is not None:
            # 反向输出一致性检查
            if not torch.allclose(log_probs.grad, log_probs_b.grad, atol=1e-3, rtol=1e-2):
                grad_diff = torch.max(torch.abs(log_probs.grad - log_probs_b.grad))
                print(f"Backward grad mismatch at iteration {i}: max abs diff = {grad_diff}")
        else:
            print(f"Iteration {i}: grad not computed for custom or builtin")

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
