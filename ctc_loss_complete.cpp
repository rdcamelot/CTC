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
 * 🔥 完整的手写 CTC 前向算法实现
 * 基于 Graves et al. (2006) 论文算法
 */
template<typename scalar_t, typename target_t>
std::tuple<at::Tensor, at::Tensor> ctc_forward_impl(
    const at::Tensor& log_probs,        // [T, N, C] 对数概率
    const at::Tensor& targets,          // [N, S] 目标序列
    const at::Tensor& input_lengths,    // [N] 输入长度
    const at::Tensor& target_lengths,   // [N] 目标长度
    int64_t blank                       // 空白标签
) {
    int64_t T = log_probs.size(0);      // 时间步数
    int64_t N = log_probs.size(1);      // 批次大小
    int64_t C = log_probs.size(2);      // 类别数
    int64_t S = targets.size(1);        // 最大目标长度
    
    // 🎯 创建输出张量
    auto neg_log_likelihood = at::zeros({N}, log_probs.options());
    auto log_alpha = at::full({N, T, 2*S+1}, -std::numeric_limits<scalar_t>::infinity(), log_probs.options());
    
    // 📊 获取数据访问器
    auto log_probs_a = log_probs.accessor<scalar_t, 3>();
    auto targets_a = targets.accessor<target_t, 2>();
    auto input_lengths_a = input_lengths.accessor<int64_t, 1>();
    auto target_lengths_a = target_lengths.accessor<int64_t, 1>();
    auto neg_log_likelihood_a = neg_log_likelihood.accessor<scalar_t, 1>();
    auto log_alpha_a = log_alpha.accessor<scalar_t, 3>();
    
    constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity();
    
    // 🔄 并行处理每个批次
    at::parallel_for(0, N, 0, [&](int64_t start, int64_t end) {
        for (int64_t n = start; n < end; ++n) {
            int64_t input_length = input_lengths_a[n];
            int64_t target_length = target_lengths_a[n];
            
            if (input_length == 0) {
                neg_log_likelihood_a[n] = target_length == 0 ? 0 : std::numeric_limits<scalar_t>::infinity();
                continue;
            }
            
            // 🏁 初始化 t=0
            log_alpha_a[n][0][0] = log_probs_a[0][n][blank];  // 空白开始
            if (target_length > 0) {
                log_alpha_a[n][0][1] = log_probs_a[0][n][targets_a[n][0]];  // 第一个字符开始
            }
            
            // 🔄 前向动态规划
            for (int64_t t = 1; t < input_length; ++t) {
                for (int64_t s = 0; s < 2*target_length+1; ++s) {
                    // 获取当前标签
                    target_t current_label;
                    if (s % 2 == 0) {
                        current_label = static_cast<target_t>(blank);
                    } else {
                        current_label = targets_a[n][s/2];
                    }
                    
                    scalar_t current_log_prob = log_probs_a[t][n][current_label];
                    
                    // 情况1：保持在当前位置
                    scalar_t sum_log_prob = log_alpha_a[n][t-1][s];
                    
                    // 情况2：从前一个位置转移
                    if (s > 0) {
                        sum_log_prob = ctc_loss_impl::log_add(sum_log_prob, log_alpha_a[n][t-1][s-1]);
                    }
                    
                    // 情况3：跳过重复字符
                    if (s > 1 && (s % 2 == 0 || targets_a[n][s/2] != targets_a[n][s/2-1])) {
                        sum_log_prob = ctc_loss_impl::log_add(sum_log_prob, log_alpha_a[n][t-1][s-2]);
                    }
                    
                    log_alpha_a[n][t][s] = sum_log_prob + current_log_prob;
                }
            }
            
            // 🎯 计算最终概率
            scalar_t final_log_prob = neginf;
            if (target_length == 0) {
                final_log_prob = log_alpha_a[n][input_length-1][0];
            } else {
                final_log_prob = log_alpha_a[n][input_length-1][2*target_length];
                if (2*target_length-1 >= 0) {
                    final_log_prob = ctc_loss_impl::log_add(final_log_prob, log_alpha_a[n][input_length-1][2*target_length-1]);
                }
            }
            
            neg_log_likelihood_a[n] = -final_log_prob;
        }
    });
    
    return std::make_tuple(neg_log_likelihood, log_alpha);
}

/**
 * 🔥 完整的手写 CTC 后向算法实现
 * 基于 Graves et al. (2006) 论文算法
 */
template<typename scalar_t, typename target_t>
at::Tensor ctc_backward_impl(
    const at::Tensor& grad_out,         // [N] 上游梯度
    const at::Tensor& log_probs,        // [T, N, C] 对数概率
    const at::Tensor& targets,          // [N, S] 目标序列
    const at::Tensor& input_lengths,    // [N] 输入长度
    const at::Tensor& target_lengths,   // [N] 目标长度
    const at::Tensor& neg_log_likelihood, // [N] 负对数似然
    const at::Tensor& log_alpha,        // [N, T, 2*S+1] 前向概率
    int64_t blank                       // 空白标签
) {
    int64_t T = log_probs.size(0);
    int64_t N = log_probs.size(1);
    int64_t C = log_probs.size(2);
    int64_t S = targets.size(1);
    
    // 🎯 创建梯度张量
    auto grad_log_probs = at::zeros_like(log_probs);
    auto log_beta = at::full({N, T, 2*S+1}, -std::numeric_limits<scalar_t>::infinity(), log_probs.options());
    
    // 📊 获取数据访问器
    auto log_probs_a = log_probs.accessor<scalar_t, 3>();
    auto targets_a = targets.accessor<target_t, 2>();
    auto input_lengths_a = input_lengths.accessor<int64_t, 1>();
    auto target_lengths_a = target_lengths.accessor<int64_t, 1>();
    auto grad_out_a = grad_out.accessor<scalar_t, 1>();
    auto neg_log_likelihood_a = neg_log_likelihood.accessor<scalar_t, 1>();
    auto log_alpha_a = log_alpha.accessor<scalar_t, 3>();
    auto grad_log_probs_a = grad_log_probs.accessor<scalar_t, 3>();
    auto log_beta_a = log_beta.accessor<scalar_t, 3>();
    
    constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity();
    
    // 🔄 并行处理每个批次
    at::parallel_for(0, N, 0, [&](int64_t start, int64_t end) {
        for (int64_t n = start; n < end; ++n) {
            int64_t input_length = input_lengths_a[n];
            int64_t target_length = target_lengths_a[n];
            scalar_t nll = neg_log_likelihood_a[n];
            
            if (input_length == 0) continue;
            
            // 🏁 初始化最后一个时间步的 beta
            if (target_length == 0) {
                log_beta_a[n][input_length-1][0] = log_probs_a[input_length-1][n][blank];
            } else {
                log_beta_a[n][input_length-1][2*target_length] = log_probs_a[input_length-1][n][blank];
                if (2*target_length-1 >= 0) {
                    target_t last_label = targets_a[n][target_length-1];
                    log_beta_a[n][input_length-1][2*target_length-1] = log_probs_a[input_length-1][n][last_label];
                }
            }
            
            // 🔄 后向动态规划
            for (int64_t t = input_length-2; t >= 0; --t) {
                for (int64_t s = 0; s < 2*target_length+1; ++s) {
                    // 获取当前标签
                    target_t current_label;
                    if (s % 2 == 0) {
                        current_label = static_cast<target_t>(blank);
                    } else {
                        current_label = targets_a[n][s/2];
                    }
                    
                    scalar_t current_log_prob = log_probs_a[t][n][current_label];
                    
                    // 从后续状态累积
                    scalar_t sum_log_prob = log_beta_a[n][t+1][s];
                    
                    if (s < 2*target_length) {
                        sum_log_prob = ctc_loss_impl::log_add(sum_log_prob, log_beta_a[n][t+1][s+1]);
                    }
                    
                    if (s < 2*target_length-1) {
                        target_t next_label = (s+2) % 2 == 0 ? static_cast<target_t>(blank) : targets_a[n][(s+2)/2];
                        if (current_label != next_label) {
                            sum_log_prob = ctc_loss_impl::log_add(sum_log_prob, log_beta_a[n][t+1][s+2]);
                        }
                    }
                    
                    log_beta_a[n][t][s] = sum_log_prob + current_log_prob;
                }
            }
            
            // 🎯 计算梯度
            for (int64_t t = 0; t < input_length; ++t) {
                for (int64_t c = 0; c < C; ++c) {
                    scalar_t grad_sum = neginf;
                    
                    // 累积所有路径的 alpha * beta
                    for (int64_t s = 0; s < 2*target_length+1; ++s) {
                        target_t label_at_s;
                        if (s % 2 == 0) {
                            label_at_s = static_cast<target_t>(blank);
                        } else {
                            label_at_s = targets_a[n][s/2];
                        }
                        
                        if (label_at_s == c) {
                            scalar_t path_prob = log_alpha_a[n][t][s] + log_beta_a[n][t][s] - log_probs_a[t][n][c];
                            grad_sum = ctc_loss_impl::log_add(grad_sum, path_prob);
                        }
                    }
                    
                    // 应用梯度公式
                    scalar_t log_prob = log_probs_a[t][n][c];
                    scalar_t gradient = std::exp(log_prob) - std::exp(grad_sum + nll - log_prob);
                    grad_log_probs_a[t][n][c] = gradient * grad_out_a[n];
                }
            }
        }
    });
    
    return grad_log_probs;
}

// ====== 自定义 Autograd Function，支持前向与反向 ======
class CTCLossFunction : public torch::autograd::Function<CTCLossFunction> {
public:
    // 前向：计算 loss，并保存需要的中间值用于反向
    static torch::Tensor forward(
        torch::autograd::AutogradContext *ctx,
        const torch::Tensor &log_probs,
        const torch::Tensor &targets,
        const torch::Tensor &input_lengths,
        const torch::Tensor &target_lengths,
        int64_t blank,
        bool /*time_major*/) {
        
        // 🔥 调用手写的前向算法
        torch::Tensor neg_nll, log_alpha;
        AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_forward", [&]() {
            if (targets.scalar_type() == at::kLong) {
                std::tie(neg_nll, log_alpha) = ctc_forward_impl<scalar_t, int64_t>(
                    log_probs, targets, input_lengths, target_lengths, blank);
            } else {
                std::tie(neg_nll, log_alpha) = ctc_forward_impl<scalar_t, int32_t>(
                    log_probs, targets, input_lengths, target_lengths, blank);
            }
        });
        
        // 保存用于 backward
        ctx->save_for_backward({log_probs, targets, input_lengths, target_lengths, neg_nll, log_alpha});
        ctx->saved_data["blank"] = blank;
        return neg_nll;
    }

    // 反向：给定 grad_output, 实现 CTC Loss 的梯度计算
    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext *ctx,
        torch::autograd::tensor_list grad_outputs) {
        
        // 获取保存变量和中间结果
        auto saved = ctx->get_saved_variables();
        auto log_probs = saved[0];
        auto targets = saved[1];
        auto input_lengths = saved[2];
        auto target_lengths = saved[3];
        auto neg_nll = saved[4];
        auto log_alpha = saved[5];
        int64_t blank = ctx->saved_data["blank"].toInt();
        torch::Tensor grad_out = grad_outputs[0];
        
        // 🔥 调用手写的后向算法
        torch::Tensor grad_log_probs;
        AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_backward", [&]() {
            if (targets.scalar_type() == at::kLong) {
                grad_log_probs = ctc_backward_impl<scalar_t, int64_t>(
                    grad_out, log_probs, targets, input_lengths, target_lengths,
                    neg_nll, log_alpha, blank);
            } else {
                grad_log_probs = ctc_backward_impl<scalar_t, int32_t>(
                    grad_out, log_probs, targets, input_lengths, target_lengths,
                    neg_nll, log_alpha, blank);
            }
        });
        
        // 返回梯度
        return {grad_log_probs, torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

// 替代 ctc_loss_complete，调用 Autograd Function
torch::Tensor ctc_loss_complete(const torch::Tensor &log_probs,
                                const torch::Tensor &targets,
                                const torch::Tensor &input_lengths,
                                const torch::Tensor &target_lengths,
                                int64_t blank,
                                bool time_major) {
  return CTCLossFunction::apply(log_probs, targets, input_lengths, target_lengths, blank, time_major);
}

// 旧的 ctc_loss_complete 函数已被替换，自定义函数将在 wrapper 中绑定
