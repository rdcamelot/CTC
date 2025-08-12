import torch
import ctc_loss_cpp
import numpy as np

def test_ctc_loss():
    """测试CTC Loss扩展"""
    print("测试CTC Loss C++扩展...")
    
    # 创建测试数据
    T = 50  # 时间步数
    N = 1   # 批次大小
    C = 5   # 类别数(包括空白符)
    
    # 随机对数概率 [T, N, C]
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    
    # 目标序列 [N, S]
    targets = torch.tensor([[1, 2, 1, 3]], dtype=torch.long)  # 一个批次的目标序列
    
    # 序列长度
    input_lengths = [T]  # 输入序列长度
    target_lengths = [4]  # 目标序列长度
    
    # 空白符索引
    blank = 0
    
    print(f"输入形状:")
    print(f"  log_probs: {log_probs.shape}")
    print(f"  targets: {targets.shape}")
    print(f"  input_lengths: {input_lengths}")
    print(f"  target_lengths: {target_lengths}")
    print(f"  blank: {blank}")
    
    try:
        # 调用C++扩展
        loss = ctc_loss_cpp.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank)
        print(f"\nCTC Loss 计算成功!")
        print(f"Loss值: {loss.item():.6f}")
        
        # 与PyTorch内置的CTC Loss比较
        pytorch_loss = torch.nn.functional.ctc_loss(
            log_probs, targets.squeeze(0), 
            torch.tensor(input_lengths), torch.tensor(target_lengths),
            blank=blank, reduction='none'
        )
        
        print(f"PyTorch内置CTC Loss: {pytorch_loss.item():.6f}")
        print(f"差异: {abs(loss.item() - pytorch_loss.item()):.6f}")
        
        return True
        
    except Exception as e:
        print(f"错误: {e}")
        return False

def test_multiple_batch():
    """测试多批次"""
    print("\n测试多批次CTC Loss...")
    
    T = 30
    N = 3
    C = 6
    
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = torch.log_softmax(log_probs, dim=-1)
    
    # 不同长度的目标序列
    targets = torch.tensor([
        [1, 2, 3, 0, 0],  # 长度3的序列，用0填充
        [2, 1, 4, 2, 0],  # 长度4的序列
        [3, 1, 0, 0, 0],  # 长度2的序列
    ], dtype=torch.long)
    
    input_lengths = [T, T-5, T-3]
    target_lengths = [3, 4, 2]
    blank = 0
    
    try:
        loss = ctc_loss_cpp.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank)
        print(f"多批次Loss: {loss}")
        print("多批次测试成功!")
        return True
    except Exception as e:
        print(f"多批次测试错误: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("CTC Loss C++ 扩展测试")
    print("=" * 50)
    
    # 测试基本功能
    success1 = test_ctc_loss()
    
    # 测试多批次
    success2 = test_multiple_batch()
    
    print("\n" + "=" * 50)
    if success1 and success2:
        print("所有测试通过! ✅")
    else:
        print("某些测试失败! ❌")
    print("=" * 50)
