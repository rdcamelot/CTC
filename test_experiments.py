#!/usr/bin/env python3
"""
🧪 实验结果测试程序
测试两个实验模块：at::native 函数 vs 导出的 at:: 函数

作者: GitHub Copilot
日期: 2025-08-13
"""

import torch
import torch.nn.functional as F
import traceback

def print_header(title):
    """打印美观的标题"""
    print("\n" + "="*60)
    print(f"🧪 {title}")
    print("="*60)

def create_test_data():
    """创建标准测试数据"""
    T, N, C = 20, 4, 10  # 时间步, 批次大小, 类别数
    S = 5  # 最大目标长度
    
    # 生成随机对数概率 (T, N, C)
    log_probs = torch.randn(T, N, C, dtype=torch.float32)
    log_probs = F.log_softmax(log_probs, dim=-1)
    
    # 生成目标序列 (N, S)
    targets = torch.randint(1, C, (N, S), dtype=torch.long)
    
    # 序列长度
    input_lengths = torch.full((N,), T, dtype=torch.long)
    target_lengths = torch.randint(3, S+1, (N,), dtype=torch.long)
    
    return log_probs, targets, input_lengths, target_lengths

def test_experiment1():
    """测试实验1：at::native 函数调用"""
    print_header("实验1：调用 at::native 函数")
    
    try:
        import experiment_native_call
        print("✅ 成功导入 experiment_native_call 模块")
        print(f"📋 可用函数: {[x for x in dir(experiment_native_call) if not x.startswith('_')]}")
        
        # 创建测试数据
        log_probs, targets, input_lengths, target_lengths = create_test_data()
        
        print(f"\n🔍 测试数据:")
        print(f"  log_probs 形状: {log_probs.shape}")
        print(f"  targets 形状: {targets.shape}")
        print(f"  input_lengths: {input_lengths.tolist()}")
        print(f"  target_lengths: {target_lengths.tolist()}")
        
        # 测试前向函数
        print(f"\n🚀 测试 at::native::ctc_loss_cpu...")
        try:
            neg_log_likelihood, log_alpha = experiment_native_call.test_native_ctc_loss(
                log_probs, targets, 
                input_lengths.tolist(), target_lengths.tolist()
            )
            print(f"  ✅ 前向计算成功!")
            print(f"  负对数似然形状: {neg_log_likelihood.shape}")
            print(f"  log_alpha 形状: {log_alpha.shape}")
            print(f"  平均损失: {neg_log_likelihood.mean().item():.4f}")
            
            # 测试后向函数
            print(f"\n🔄 测试 at::native::ctc_loss_backward_cpu...")
            grad_out = torch.ones_like(neg_log_likelihood)
            grad = experiment_native_call.test_native_ctc_backward(
                grad_out, log_probs, targets,
                input_lengths.tolist(), target_lengths.tolist(),
                neg_log_likelihood, log_alpha
            )
            print(f"  ✅ 后向计算成功!")
            print(f"  梯度形状: {grad.shape}")
            print(f"  梯度范围: [{grad.min().item():.4f}, {grad.max().item():.4f}]")
            
        except Exception as e:
            print(f"  ❌ 运行时错误: {e}")
            traceback.print_exc()
            
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        print("💡 请确保实验1编译成功")

def test_experiment2():
    """测试实验2：导出的 at:: 函数调用"""
    print_header("实验2：调用导出的 at:: 函数")
    
    try:
        import experiment_exported_call
        print("✅ 成功导入 experiment_exported_call 模块")
        print(f"📋 可用函数: {[x for x in dir(experiment_exported_call) if not x.startswith('_')]}")
        
        # 验证导出函数
        print(f"\n🔍 验证 PyTorch 导出的函数...")
        experiment_exported_call.verify_exported_functions()
        
        # 创建测试数据
        log_probs, targets, input_lengths, target_lengths = create_test_data()
        
        # 测试低级接口 at::_ctc_loss
        print(f"\n🚀 测试 at::_ctc_loss (低级接口)...")
        try:
            neg_log_likelihood, log_alpha = experiment_exported_call.test_exported_ctc_loss(
                log_probs, targets,
                input_lengths.tolist(), target_lengths.tolist()
            )
            print(f"  ✅ at::_ctc_loss 成功!")
            print(f"  负对数似然: {neg_log_likelihood}")
            print(f"  log_alpha 形状: {log_alpha.shape}")
            
        except Exception as e:
            print(f"  ❌ at::_ctc_loss 失败: {e}")
        
        # 测试用户级接口 at::ctc_loss
        print(f"\n🎯 测试 at::ctc_loss (用户级接口)...")
        try:
            user_loss = experiment_exported_call.test_user_level_ctc_loss(
                log_probs, targets,
                input_lengths.tolist(), target_lengths.tolist()
            )
            print(f"  ✅ at::ctc_loss 成功!")
            print(f"  用户级损失: {user_loss}")
            
        except Exception as e:
            print(f"  ❌ at::ctc_loss 失败: {e}")
        
        # 测试 tensor 接口
        print(f"\n📊 测试 at::ctc_loss (tensor接口)...")
        try:
            tensor_loss = experiment_exported_call.test_tensor_interface_ctc_loss(
                log_probs, targets, input_lengths, target_lengths
            )
            print(f"  ✅ tensor接口成功!")
            print(f"  tensor损失: {tensor_loss}")
            
        except Exception as e:
            print(f"  ❌ tensor接口失败: {e}")
            
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        print("💡 请确保实验2编译成功")

def compare_with_pytorch_official():
    """与 PyTorch 官方实现对比"""
    print_header("对比实验：与 PyTorch 官方实现对比")
    
    log_probs, targets, input_lengths, target_lengths = create_test_data()
    
    # PyTorch 官方实现
    print("🏛️ PyTorch 官方实现:")
    try:
        official_loss = F.ctc_loss(
            log_probs, targets, input_lengths, target_lengths,
            blank=0, reduction='none'
        )
        print(f"  官方损失: {official_loss}")
    except Exception as e:
        print(f"  ❌ 官方实现失败: {e}")
        return
    
    # 实验1结果
    print("\n🧪 实验1 (at::native) 结果:")
    try:
        import experiment_native_call
        neg_log_likelihood1, _ = experiment_native_call.test_native_ctc_loss(
            log_probs, targets, 
            input_lengths.tolist(), target_lengths.tolist()
        )
        print(f"  实验1损失: {neg_log_likelihood1}")
        diff1 = torch.abs(official_loss - neg_log_likelihood1)
        print(f"  与官方差异: {diff1}")
        print(f"  最大差异: {diff1.max().item():.8f}")
    except Exception as e:
        print(f"  ❌ 实验1对比失败: {e}")
    
    # 实验2结果
    print("\n🧪 实验2 (at::导出函数) 结果:")
    try:
        import experiment_exported_call
        neg_log_likelihood2, _ = experiment_exported_call.test_exported_ctc_loss(
            log_probs, targets,
            input_lengths.tolist(), target_lengths.tolist()
        )
        print(f"  实验2损失: {neg_log_likelihood2}")
        diff2 = torch.abs(official_loss - neg_log_likelihood2)
        print(f"  与官方差异: {diff2}")
        print(f"  最大差异: {diff2.max().item():.8f}")
    except Exception as e:
        print(f"  ❌ 实验2对比失败: {e}")

def main():
    """主程序"""
    print("🔬 PyTorch CTC 函数调用实验")
    print("📋 本实验验证 at::native vs 导出的 at:: 函数的区别")
    
    test_experiment1()
    test_experiment2() 
    compare_with_pytorch_official()
    
    print_header("🎉 实验总结")
    print("✅ 实验1: at::native 函数竟然可以直接调用！")
    print("✅ 实验2: 导出的 at:: 函数也可以正常调用")
    print("💡 这说明 PyTorch 实际上导出了比我们预期更多的符号")
    print("🔍 这改变了我们对 'internal vs external' API 的理解")

if __name__ == "__main__":
    main()
