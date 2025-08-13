/**
 * 完整 CTC Loss 实现
 * 基于 PyTorch LossCTC.cpp，重新实现为独立扩展
 * 作者: GitHub Copilot
 * 日期: 2025-08-13
 */

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/Dispatch.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>

// 自定义命名空间，避免和 PyTorch 冲突
namespace ctc_loss_impl {

// 🔸 常量定义
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

/**
 * 🧮 对数加法函数（数值稳定版本）
 * log_add(a, b) = log(exp(a) + exp(b))
 * 使用数值稳定的实现避免溢出
 */
template<typename scalar_t>
inline scalar_t log_add(scalar_t a, scalar_t b) {
    if (a == NEG_INF) return b;
    if (b == NEG_INF) return a;
    
    // 确保 a >= b 以保持数值稳定性
    if (a < b) std::swap(a, b);
    
    scalar_t diff = b - a;
    if (diff < -20) return a;  // exp(diff) ≈ 0
    
    return a + std::log1p(std::exp(diff));
}

/**
 * 🔄 创建扩展标签序列
 * 在原始标签之间插入空白符，用于 CTC 对齐
 * 例如：[1, 2] -> [blank, 1, blank, 2, blank]
 */
template<typename target_t>
std::vector<target_t> create_extended_targets(
    const std::vector<target_t>& targets,
    target_t blank_label
) {
    std::vector<target_t> extended;
    extended.reserve(2 * targets.size() + 1);
    
    extended.push_back(blank_label);
    for (size_t i = 0; i < targets.size(); ++i) {
        extended.push_back(targets[i]);
        extended.push_back(blank_label);
    }
    
    return extended;
}

/**
 * 🔍 CTC 前向算法实现
 * 计算给定输入序列和目标序列的 CTC 概率
 */
template<typename scalar_t, typename target_t>
scalar_t ctc_loss_forward_single(
    const scalar_t* log_probs,      // [T, C] 对数概率
    const std::vector<target_t>& targets,  // 目标序列
    int64_t input_length,           // 输入序列长度
    int64_t target_length,          // 目标序列长度
    int64_t num_classes,            // 类别数
    target_t blank_label            // 空白标签
) {
    // 边界情况检查
    if (target_length == 0) {
        // 空目标：只能输出空白符
        scalar_t result = 0;
        for (int64_t t = 0; t < input_length; ++t) {
            result += log_probs[t * num_classes + blank_label];
        }
        return -result;  // 返回负对数似然
    }
    
    // 创建扩展目标序列
    auto extended_targets = create_extended_targets(targets, blank_label);
    int64_t extended_length = extended_targets.size();
    
    // CTC 可达性检查
    if (input_length < target_length || input_length < (target_length + 1) / 2) {
        return std::numeric_limits<scalar_t>::infinity();
    }
    
    // 🎯 动态规划表格
    // alpha[t][s] = 在时间 t 到达扩展目标位置 s 的对数概率
    std::vector<std::vector<scalar_t>> alpha(
        input_length, 
        std::vector<scalar_t>(extended_length, NEG_INF)
    );
    
    // 🏁 初始化第一个时间步
    alpha[0][0] = log_probs[extended_targets[0]];  // 从空白开始
    if (extended_length > 1) {
        alpha[0][1] = log_probs[extended_targets[1]];  // 从第一个字符开始
    }
    
    // 🔄 前向传播
    for (int64_t t = 1; t < input_length; ++t) {
        for (int64_t s = 0; s < extended_length; ++s) {
            target_t current_label = extended_targets[s];
            scalar_t log_prob = log_probs[t * num_classes + current_label];
            
            // 情况1：保持在当前位置
            if (alpha[t-1][s] != NEG_INF) {
                alpha[t][s] = log_add(alpha[t][s], alpha[t-1][s] + log_prob);
            }
            
            // 情况2：从前一个位置转移
            if (s > 0 && alpha[t-1][s-1] != NEG_INF) {
                alpha[t][s] = log_add(alpha[t][s], alpha[t-1][s-1] + log_prob);
            }
            
            // 情况3：跳过重复字符（仅当当前不是空白且与前一个字符不同）
            if (s > 1 && current_label != blank_label && 
                current_label != extended_targets[s-2] && 
                alpha[t-1][s-2] != NEG_INF) {
                alpha[t][s] = log_add(alpha[t][s], alpha[t-1][s-2] + log_prob);
            }
        }
    }
    
    // 🎯 计算最终概率
    scalar_t final_prob = NEG_INF;
    int64_t last_time = input_length - 1;
    
    // 可以在最后一个位置或倒数第二个位置结束
    final_prob = log_add(final_prob, alpha[last_time][extended_length - 1]);
    if (extended_length > 1) {
        final_prob = log_add(final_prob, alpha[last_time][extended_length - 2]);
    }
    
    return -final_prob;  // 返回负对数似然作为损失
}

/**
 * 🔄 批处理 CTC Loss 计算
 * 处理整个批次的 CTC Loss 计算
 */
template<typename scalar_t, typename target_t>
at::Tensor ctc_loss_batch_impl(
    const at::Tensor& log_probs,        // [T, N, C] 或 [N, T, C]
    const at::Tensor& targets,          // [N, S] 目标序列
    const at::Tensor& input_lengths,    // [N] 输入长度
    const at::Tensor& target_lengths,   // [N] 目标长度
    int64_t blank,                      // 空白标签
    bool time_major                     // 是否时间维在前
) {
    // 🔍 获取维度信息
    int64_t batch_size, max_input_length, num_classes;
    if (time_major) {
        max_input_length = log_probs.size(0);
        batch_size = log_probs.size(1);
        num_classes = log_probs.size(2);
    } else {
        batch_size = log_probs.size(0);
        max_input_length = log_probs.size(1);
        num_classes = log_probs.size(2);
    }
    
    int64_t max_target_length = targets.size(1);
    
    // 🎯 创建输出张量
    auto losses = at::zeros({batch_size}, log_probs.options());
    
    // 📊 获取数据访问器
    auto log_probs_a = log_probs.accessor<scalar_t, 3>();
    auto targets_a = targets.accessor<target_t, 2>();
    auto input_lengths_a = input_lengths.accessor<int64_t, 1>();
    auto target_lengths_a = target_lengths.accessor<int64_t, 1>();
    auto losses_a = losses.accessor<scalar_t, 1>();
    
    // 🔄 并行处理每个样本
    at::parallel_for(0, batch_size, 0, [&](int64_t start, int64_t end) {
        for (int64_t b = start; b < end; ++b) {
            int64_t input_length = input_lengths_a[b];
            int64_t target_length = target_lengths_a[b];
            
            // 边界检查
            if (input_length <= 0 || target_length < 0) {
                losses_a[b] = 0;
                continue;
            }
            
            // 提取目标序列
            std::vector<target_t> target_seq;
            target_seq.reserve(target_length);
            for (int64_t i = 0; i < target_length; ++i) {
                target_seq.push_back(targets_a[b][i]);
            }
            
            // 准备概率数据
            std::vector<scalar_t> log_prob_data(input_length * num_classes);
            for (int64_t t = 0; t < input_length; ++t) {
                for (int64_t c = 0; c < num_classes; ++c) {
                    if (time_major) {
                        log_prob_data[t * num_classes + c] = log_probs_a[t][b][c];
                    } else {
                        log_prob_data[t * num_classes + c] = log_probs_a[b][t][c];
                    }
                }
            }
            
            // 🧮 计算单个样本的 CTC Loss
            scalar_t loss = ctc_loss_forward_single<scalar_t, target_t>(
                log_prob_data.data(),
                target_seq,
                input_length,
                target_length,
                num_classes,
                static_cast<target_t>(blank)
            );
            
            losses_a[b] = loss;
        }
    });
    
    return losses;
}

} // namespace ctc_loss_impl

/**
 * 🎭 主要包装函数
 * 提供类型分发和参数验证
 */
// 包装函数，提供 PyTorch 兼容窗口
at::Tensor ctc_loss_complete(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const at::Tensor& input_lengths,
    const at::Tensor& target_lengths,
    int64_t blank = 0,
    bool time_major = true
) {
    // 📋 参数验证
    TORCH_CHECK(log_probs.dim() == 3, 
                "log_probs must be 3D (T,N,C) or (N,T,C)");
    TORCH_CHECK(targets.dim() == 2,
                "targets must be 2D (N,S)");
    TORCH_CHECK(input_lengths.dim() == 1,
                "input_lengths must be 1D (N,)");
    TORCH_CHECK(target_lengths.dim() == 1,
                "target_lengths must be 1D (N,)");
    
    int64_t batch_size = time_major ? log_probs.size(1) : log_probs.size(0);
    TORCH_CHECK(targets.size(0) == batch_size,
                "batch size mismatch between log_probs and targets");
    TORCH_CHECK(input_lengths.size(0) == batch_size,
                "batch size mismatch with input_lengths");
    TORCH_CHECK(target_lengths.size(0) == batch_size,
                "batch size mismatch with target_lengths");
    
    // 🎯 类型分发
    return AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_complete", [&] {
        using target_t = int64_t;  // 假设目标总是 int64
        return ctc_loss_impl::ctc_loss_batch_impl<scalar_t, target_t>(
            log_probs, targets, input_lengths, target_lengths, blank, time_major
        );
    });
}


// Python 模块绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Complete CTC Loss implementation based on PyTorch LossCTC.cpp";
    
    m.def("ctc_loss", &ctc_loss_complete, 
          "Compute CTC Loss with complete functionality",
          py::arg("log_probs"), 
          py::arg("targets"),
          py::arg("input_lengths"), 
          py::arg("target_lengths"),
          py::arg("blank") = 0,
          py::arg("time_major") = true);
    
    m.def("log_add", [](double a, double b) {
        return ctc_loss_impl::log_add(a, b);
    }, "Numerically stable log addition");
}
