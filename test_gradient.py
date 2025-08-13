#!/usr/bin/env python
"""
简化的 CTC 梯度测试
"""

import torch
import ctc_ext

def test_gradient():
    """测试梯度计算"""
    print("🔍 测试梯度计算...")
    
    torch.manual_seed(42)
    
    # 创建简单测试数据
    T, N, C = 3, 1, 3  
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    log_probs.requires_grad_(True)  # 确保需要梯度
    
    targets = torch.tensor([[1]], dtype=torch.long)
    input_lengths = torch.tensor([3], dtype=torch.long)
    target_lengths = torch.tensor([1], dtype=torch.long)
    
    print(f"📊 输入: {log_probs.shape}, requires_grad={log_probs.requires_grad}")
    
    # 计算损失
    loss = ctc_ext.ctc_loss(
        log_probs=log_probs,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank=0
    )
    
    print(f"✅ 损失计算成功: {loss.item():.6f}")
    
    # 反向传播
    loss.backward()
    
    print(f"✅ 反向传播成功!")
    print(f"📊 梯度形状: {log_probs.grad.shape}")
    print(f"🔍 梯度统计: mean={log_probs.grad.mean().item():.6f}, std={log_probs.grad.std().item():.6f}")
    print(f"📈 梯度范围: [{log_probs.grad.min().item():.6f}, {log_probs.grad.max().item():.6f}]")
    
    return loss

if __name__ == "__main__":
    print("🎯 CTC 梯度验证测试")
    print("=" * 30)
    
    test_gradient()
    
    print("\n🎉 梯度测试完成!")
