"""
CTC Loss C++ 扩展使用示例

这个文件展示了如何使用编译好的CTC Loss C++扩展来进行:
1. 基本的CTC Loss计算
2. 语音识别场景的应用
3. 与PyTorch内置函数的性能对比
"""

import torch
import ctc_loss_cpp
import numpy as np
import time

def create_speech_recognition_example():
    """创建一个语音识别的示例数据"""
    print("=" * 60)
    print("语音识别CTC Loss示例")
    print("=" * 60)
    
    # 模拟语音识别参数
    vocab_size = 29  # 26个字母 + 空格 + 空白符 + 结束符
    seq_length = 100  # 音频特征序列长度
    batch_size = 4
    
    # 模拟神经网络输出的对数概率
    # 实际应用中，这通常来自RNN/Transformer的输出
    logits = torch.randn(seq_length, batch_size, vocab_size)
    log_probs = torch.log_softmax(logits, dim=-1)
    
    # 模拟目标文本序列
    # 0: 空白符, 1-26: a-z, 27: 空格, 28: 结束符
    max_target_len = 15
    targets = torch.zeros((batch_size, max_target_len), dtype=torch.long)
    
    # 为每个样本设置不同的目标序列
    targets[0, :11] = torch.tensor([8, 5, 12, 12, 15, 27, 23, 15, 18, 12, 4])  # "hello world"
    targets[1, :13] = torch.tensor([20, 8, 19, 27, 9, 19, 27, 1, 27, 20, 5, 19, 20])  # "this is a test"
    targets[2, :8] = torch.tensor([3, 20, 3, 27, 12, 15, 19, 19])  # "ctc loss"
    targets[3, :6] = torch.tensor([16, 25, 20, 8, 15, 14])  # "python"
    
    # 实际序列长度
    input_lengths = [seq_length, seq_length-10, seq_length-5, seq_length-15]
    target_lengths = [11, 13, 8, 6]
    
    blank = 0  # 空白符索引
    
    print(f"数据形状:")
    print(f"  log_probs: {log_probs.shape}")
    print(f"  targets: {targets.shape}")
    print(f"  input_lengths: {input_lengths}")
    print(f"  target_lengths: {target_lengths}")
    print(f"  词汇表大小: {vocab_size}")
    print(f"  空白符索引: {blank}")
    
    return log_probs, targets, input_lengths, target_lengths, blank

def benchmark_ctc_loss(log_probs, targets, input_lengths, target_lengths, blank, num_runs=100):
    """基准测试CTC Loss计算性能"""
    print("\n" + "=" * 60)
    print("性能基准测试")
    print("=" * 60)
    
    # 预热
    for _ in range(5):
        _ = ctc_loss_cpp.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank)
        _ = torch.nn.functional.ctc_loss(
            log_probs, targets.view(-1)[:sum(target_lengths)], 
            torch.tensor(input_lengths), torch.tensor(target_lengths),
            blank=blank, reduction='none'
        )
    
    # 测试我们的C++实现
    start_time = time.time()
    for _ in range(num_runs):
        loss_cpp = ctc_loss_cpp.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank)
    cpp_time = time.time() - start_time
    
    # 测试PyTorch内置实现
    # 需要将targets重新格式化为1D tensor
    targets_1d = []
    for i, tl in enumerate(target_lengths):
        targets_1d.extend(targets[i][:tl].tolist())
    targets_1d = torch.tensor(targets_1d, dtype=torch.long)
    
    start_time = time.time()
    for _ in range(num_runs):
        loss_pytorch = torch.nn.functional.ctc_loss(
            log_probs, targets_1d,
            torch.tensor(input_lengths), torch.tensor(target_lengths),
            blank=blank, reduction='none'
        )
    pytorch_time = time.time() - start_time
    
    print(f"运行次数: {num_runs}")
    print(f"C++扩展平均时间: {cpp_time/num_runs*1000:.3f} ms")
    print(f"PyTorch内置平均时间: {pytorch_time/num_runs*1000:.3f} ms")
    print(f"速度比: {pytorch_time/cpp_time:.2f}x")
    
    # 比较结果
    print(f"\n结果比较:")
    print(f"C++扩展Loss: {loss_cpp}")
    print(f"PyTorch Loss: {loss_pytorch}")
    print(f"平均差异: {torch.mean(torch.abs(loss_cpp - loss_pytorch)).item():.6f}")

def advanced_usage_example():
    """高级用法示例"""
    print("\n" + "=" * 60)
    print("高级用法示例")
    print("=" * 60)
    
    # 不同长度的序列批次处理
    batch_sizes = [1, 4, 8, 16]
    
    for batch_size in batch_sizes:
        print(f"\n批次大小: {batch_size}")
        
        # 随机生成不同长度的序列
        max_input_length = np.random.randint(50, 150)
        max_target_length = np.random.randint(10, 30)
        vocab_size = 50
        
        # 生成随机长度
        input_lengths = [np.random.randint(30, max_input_length) for _ in range(batch_size)]
        target_lengths = [np.random.randint(5, max_target_length) for _ in range(batch_size)]
        
        # 生成数据
        max_input_len = max(input_lengths)
        max_target_len = max(target_lengths)
        
        log_probs = torch.randn(max_input_len, batch_size, vocab_size)
        log_probs = torch.log_softmax(log_probs, dim=-1)
        
        targets = torch.randint(1, vocab_size-1, (batch_size, max_target_len), dtype=torch.long)
        
        try:
            start_time = time.time()
            loss = ctc_loss_cpp.ctc_loss(log_probs, targets, input_lengths, target_lengths, 0)
            compute_time = time.time() - start_time
            
            print(f"  计算时间: {compute_time*1000:.3f} ms")
            print(f"  Loss范围: [{loss.min().item():.3f}, {loss.max().item():.3f}]")
            print(f"  平均Loss: {loss.mean().item():.3f}")
            
        except Exception as e:
            print(f"  错误: {e}")

def gradient_computation_example():
    """梯度计算示例"""
    print("\n" + "=" * 60)
    print("梯度计算示例 (使用PyTorch内置函数)")
    print("=" * 60)
    
    # 创建需要梯度的张量
    seq_length, batch_size, vocab_size = 50, 2, 10
    
    # 模拟神经网络参数
    logits = torch.randn(seq_length, batch_size, vocab_size, requires_grad=True)
    log_probs = torch.log_softmax(logits, dim=-1)
    
    targets = torch.tensor([1, 2, 3, 4, 2, 3, 1, 5], dtype=torch.long)  # 拼接格式
    input_lengths = torch.tensor([seq_length, seq_length-5])
    target_lengths = torch.tensor([4, 4])
    
    # 使用PyTorch内置函数计算loss (支持自动求导)
    loss = torch.nn.functional.ctc_loss(
        log_probs, targets, input_lengths, target_lengths, 
        blank=0, reduction='mean'
    )
    
    print(f"Loss: {loss.item():.6f}")
    
    # 反向传播
    loss.backward()
    
    print(f"梯度计算完成!")
    print(f"Logits梯度形状: {logits.grad.shape}")
    print(f"梯度统计:")
    print(f"  最小值: {logits.grad.min().item():.6f}")
    print(f"  最大值: {logits.grad.max().item():.6f}")
    print(f"  平均值: {logits.grad.mean().item():.6f}")
    print(f"  标准差: {logits.grad.std().item():.6f}")
    
    print("\n注意: 当前的C++扩展还未实现自动求导功能。")
    print("如需要梯度计算，建议:")
    print("1. 使用PyTorch内置的ctc_loss函数")
    print("2. 或者扩展C++代码实现backward函数")

if __name__ == "__main__":
    print("CTC Loss C++ 扩展完整示例")
    print("作者: GitHub Copilot")
    print("功能: 演示如何使用自定义CTC Loss扩展")
    
    # 创建语音识别示例
    log_probs, targets, input_lengths, target_lengths, blank = create_speech_recognition_example()
    
    # 基本使用
    print("\n基本CTC Loss计算:")
    loss = ctc_loss_cpp.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank)
    print(f"Loss结果: {loss}")
    
    # 性能基准测试
    benchmark_ctc_loss(log_probs, targets, input_lengths, target_lengths, blank, num_runs=50)
    
    # 高级用法示例
    advanced_usage_example()
    
    # 梯度计算示例
    gradient_computation_example()
    
    print("\n" + "=" * 60)
    print("示例运行完成! 🎉")
    print("你现在可以在自己的项目中使用 ctc_loss_cpp.ctc_loss() 函数了!")
    print("=" * 60)
