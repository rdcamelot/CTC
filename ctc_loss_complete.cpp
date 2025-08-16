#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/Dispatch.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>

namespace ctc_loss_impl {
constexpr double neginf = -std::numeric_limits<double>::infinity();

/**
 * 对数加法函数（数值稳定版本）
 * log_add(a, b) = log(exp(a) + exp(b))
 */
template<typename scalar_t>
inline scalar_t log_add(scalar_t a, scalar_t b) {
    if (a == neginf) return b;
    if (b == neginf) return a;
    
    if (a < b) std::swap(a, b);
    
    scalar_t diff = b - a;
    if (diff < -20) return a;
    
    return a + std::log1p(std::exp(diff));
    // 等价于 log(1 + exp(diff))
}

/**
 * 创建扩展标签序列
 * 在原始标签之间插入空白符，用于 CTC 对齐
 * 例如：[1, 2] -> [blank, 1, blank, 2, blank]
 */
template<typename target_t>
std::vector<target_t> exten_targets ( const std::vector<target_t>& targets, target_t blank_label) {
    std::vector<target_t> extended;
    extended.reserve(2 * targets.size() + 1);
    
    extended.push_back(blank_label);
    for (int i = 0; i < targets.size(); i++) {
        extended.push_back(targets[i]);
        extended.push_back(blank_label);
    }
    
    return extended;
}

// O(1) 查询扩展标签序列元素，避免实际构造
// 对偶数位置和填充位置返回空白
template<typename target_t>
static inline target_t get_target_prime(const target_t* target,
                                        int64_t idx,
                                        int64_t BLANK,
                                        int64_t target_length) {
    if (idx % 2 == 0) {
        return static_cast<target_t>(BLANK);
    }
    int64_t pos = idx / 2;
    // 判断是否是填充位置
    if (pos < 0 || pos >= target_length) {
        return static_cast<target_t>(BLANK);
    }
    return target[pos];
}


/**
 * 单个样本的前向动态规划算法
 * 返回这个样本的概率和前向概率（对数域下）
 */
template<typename scalar_t, typename target_t>
std::tuple<scalar_t, at::Tensor> ctc_loss_forward_single(
    const at::Tensor& log_probs,           // [T, C] 对数概率；T-时间步数，C-类别数
    const at::Tensor& targets,             // [S] 目标序列
    int64_t input_length,           // 输入序列长度
    int64_t target_length,          // 目标序列长度
    int64_t num_classes,            // 类别数
    target_t blank_label            // 空白标签
) {    
    // 创建 log_alpha 张量
    int64_t extended_length = 2 * target_length + 1;
    auto log_alpha = at::full({input_length, extended_length}, neginf, log_probs.options());
    auto log_alpha_a = log_alpha.accessor<scalar_t, 2>();
    
    if (input_length == 0) {
        scalar_t res = target_length == 0 ? 0 : -std::numeric_limits<scalar_t>::infinity();
        return std::make_tuple(-res, log_alpha);
    }

    // 获取对数概率和目标访问器
    auto log_probs_a = log_probs.accessor<scalar_t, 2>();
    auto targets_a = targets.accessor<target_t, 1>();
    // 扩展长度：2*target_length + 1，无需实际构造
    
    // CTC 可达性检查
    if (input_length < target_length) { // 真实值的长度不能超过预测值的长度
        return std::make_tuple(std::numeric_limits<scalar_t>::infinity(), log_alpha);
    }
    
    // std::vector alpha(input_length, std::vector<scalar_t>(extended_length, neginf));

    // 初始化 t=0，使用 get_target_prime 获取标签
    log_alpha_a[0][0] = log_probs_a[0][get_target_prime(targets_a.data(), 0, blank_label, target_length)];  // 从空白开始
    if (extended_length > 1) {
        log_alpha_a[0][1] = log_probs_a[0][get_target_prime(targets_a.data(), 1, blank_label, target_length)];  // 从第一个字符开始
    }
    
    // 前向传播
    for (int64_t t = 1; t < input_length; t++) {
        for (int64_t s = 0; s < extended_length; s++) {
            target_t current = get_target_prime(targets_a.data(), s, blank_label, target_length);
            scalar_t log_prob = log_probs_a[t][current];
            
            // 停留
            if (log_alpha_a[t - 1][s] != neginf) {
                // 直接相加 (+ log_prob) 是在同一条路径上连续乘概率（对数域就是加法）。
                // log_add 是把多条不同路径的概率“累加”到一起。
                log_alpha_a[t][s] = log_add(log_alpha_a[t][s], log_alpha_a[t - 1][s] + log_prob);
            }
            
            // 前一个位置转移
            if (s > 0 && log_alpha_a[t - 1][s - 1] != neginf) {
                log_alpha_a[t][s] = log_add(log_alpha_a[t][s], log_alpha_a[t - 1][s - 1] + log_prob);
            }
            
            // 跳跃两格：当前不是空白且与前一个字符不同
            if (s > 1 && log_alpha_a[t - 1][s - 2] != neginf) {
                target_t pre_2 = get_target_prime(targets_a.data(), s - 2, blank_label, target_length);
                if (current != blank_label && current != pre_2) {
                    log_alpha_a[t][s] = log_add(log_alpha_a[t][s], log_alpha_a[t - 1][s - 2] + log_prob);
                }
            }
        }
    }
    
    // 计算最终概率
    scalar_t final_prob = neginf;
    int64_t last_time = input_length - 1;
    // log_alpha 已经累积并归一化完毕
    final_prob = log_add(final_prob, log_alpha_a[last_time][extended_length - 1]);
    if (extended_length > 1) {
        final_prob = log_add(final_prob, log_alpha_a[last_time][extended_length - 2]);
    }
    
    return std::make_tuple(-final_prob, log_alpha);
}

/**
 * 批处理 CTC Loss 前向计算
 */
template<typename scalar_t, typename target_t>
std::tuple<at::Tensor, at::Tensor> ctc_loss_forward_impl(
    const at::Tensor& log_probs,        // [T, N, C] 或 [N, T, C]
    const at::Tensor& targets,          // [N, S] 目标序列
    const at::Tensor& input_lengths,    // [N] 输入长度
    const at::Tensor& target_lengths,   // [N] 目标长度
    int64_t blank,                      // 空白标签
    bool time_major                     // 是否时间维在前
) {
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
    
    // 输出张量
    // 创建一个长度为 `batch_size` 的一维张量，log_probs.options 拷贝它的 dtype,device 等属性
    auto losses = at::zeros({batch_size}, log_probs.options()); // 每个样本的 CTC 损失
    // 创建 batch log_alpha
    auto batch_log_alpha = at::full({batch_size, max_input_length, 2 * max_target_length + 1}, neginf, log_probs.options());

    // 获取数据访问器
    auto log_probs_a = log_probs.accessor<scalar_t, 3>();
    auto targets_a = targets.accessor<target_t, 2>();
    auto input_lengths_a = input_lengths.accessor<int64_t, 1>();
    auto target_lengths_a = target_lengths.accessor<int64_t, 1>();
    auto losses_a = losses.accessor<scalar_t, 1>();
    auto batch_log_alpha_a = batch_log_alpha.accessor<scalar_t, 3>();
    
    // 并行处理每个样本
    // 第一个参数 0 和第二个参数 batch_size 指明了要并行的索引区间 [0, batch_size)
    // 第三个参数为 0 表明根据数据量等自行切块
    // 最后的lambda中 start 和 end 就是一个线程子区间中的起止索引
    at::parallel_for(0, batch_size, 0, [&](int64_t start, int64_t end) {
        // 该块中的样本逐个计算
        // 所有线程并行运行
        for (int64_t b = start; b < end; b++) {
            int64_t input_length = input_lengths_a[b];
            int64_t target_length = target_lengths_a[b];
            
            // 边界检查
            if (input_length <= 0 || target_length < 0) {
                losses_a[b] = 0;
                continue;
            }
            
            // contiguous() 确保在内存中是连续存储的
            // 如果 time_major ，表示为 [T, N, C]，批次维在第一维，因此用 select 在第一维上切片
            at::Tensor sample_log_probs = time_major ? log_probs.select(1, b).contiguous() : log_probs[b].contiguous();
            at::Tensor sample_targets = targets.select(0, b);
            
            // 调用单样本前向算法
            scalar_t loss;
            at::Tensor single_log_alpha;
            std::tie(loss, single_log_alpha) = ctc_loss_forward_single<scalar_t, target_t>(
                sample_log_probs,
                sample_targets,
                input_length,
                target_length,
                num_classes,
                static_cast<target_t>(blank)
            );
            
            losses_a[b] = loss;

            // // 拷贝到 batch_log_alpha（使用 Tensor 索引而非 accessor）
            // batch_log_alpha[b].copy_(single_log_alpha);

            // 只拷贝每个样本实际的 log_alpha 子区间，避免整体维度不匹配
            {
                int64_t Tn = input_length;
                int64_t Sn = target_length;
                int64_t extn = 2 * Sn + 1;
                // batch_log_alpha[b] 是第 b 个样本的完整前向缓冲区，形状为 [max_T, 2 * max_S + 1]
                // 因此需要narrow 到 [0:Tn) 和 [0:extn)
                auto dst = batch_log_alpha[b].narrow(0, 0, Tn).narrow(1, 0, extn);
                dst.copy_(single_log_alpha);
            }
        }
    });
    
    return std::make_tuple(losses, batch_log_alpha);
}

// 单样本后向算法
template<typename scalar_t, typename target_t>
at::Tensor ctc_loss_backward_single(
    scalar_t grad_out,                      // 单样本上游梯度
    const at::Tensor& sample_log_probs,     // [T, C]
    const at::Tensor& sample_targets,       // [S]
    int64_t input_length,
    int64_t target_length,
    scalar_t nll_single,                    // 单样本负对数似然，用于归一化
    const at::Tensor& sample_log_alpha,     // [T, 2 * S + 1]
    int64_t blank
) {
    int64_t T = input_length;
    int64_t L = 2 * target_length + 1;
    // 创建并初始化 log_beta
    auto log_beta = at::full({T, L}, neginf, sample_log_probs.options());
    auto log_beta_a = log_beta.accessor<scalar_t, 2>();
    auto log_probs_a = sample_log_probs.accessor<scalar_t, 2>();
    auto targets_a = sample_targets.accessor<target_t, 1>();
    auto log_alpha_a = sample_log_alpha.accessor<scalar_t, 2>();
    
    // 初始化最后一个时间步 beta
    if (target_length == 0) {
        log_beta_a[T - 1][0] = log_probs_a[T - 1][blank];
    } else {
        log_beta_a[T - 1][2 * target_length] = log_probs_a[T - 1][blank];
        if (2 * target_length - 1 >= 0) {
            log_beta_a[T - 1][2 * target_length - 1] = log_probs_a[T - 1][targets_a[target_length - 1]];
        }
    }
    // 后向动态规划
    for (int64_t t = T - 2; t >= 0; t--) {
        for (int64_t s = 0; s < L; s++) {
            target_t cur_label = get_target_prime(targets_a.data(), s, blank, target_length);
            scalar_t log_prob = log_probs_a[t][cur_label];
            scalar_t sum = log_beta_a[t + 1][s];
            if (s + 1 < L) sum = log_add(sum, log_beta_a[t + 1][s + 1]);
            if (s + 2 < L) {
                // 安全索引后继两步标签，并仅当标签不相同才累加
                target_t nxt_label = get_target_prime(targets_a.data(), s + 2, blank, target_length);
                if (nxt_label != cur_label) sum = log_add(sum, log_beta_a[t + 1][s + 2]);
            }
            log_beta_a[t][s] = sum + log_prob;
        }
    }
    // 计算样本梯度
    auto grad_single = at::zeros_like(sample_log_probs);
    auto grad_single_a = grad_single.accessor<scalar_t, 2>();
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < log_probs_a.size(1); ++c) {
            scalar_t grad_sum = neginf;
            for (int64_t s = 0; s < L; ++s) {
                target_t lbl = get_target_prime(targets_a.data(), s, blank, target_length);
                if (lbl == c) {
                    // 累加 log_alpha + log_beta
                    // 在对数域里先把乘法（概率相乘）转成加法，再用数值稳定的 log-sum-exp 合并多条路径的概率
                    grad_sum = log_add(grad_sum, log_alpha_a[t][s] + log_beta_a[t][s]);
                }
            }
            // 梯度进行归一化：exp(lp) - exp( log_add(alpha+beta)_s + nll - lp )
            scalar_t gradient = std::exp(log_probs_a[t][c]) - std::exp(grad_sum + nll_single - log_probs_a[t][c]);
            grad_single_a[t][c] = gradient * grad_out;
        }
    }
    return grad_single;
}

template<typename scalar_t, typename target_t>
at::Tensor ctc_loss_backward_impl(
    const at::Tensor& grad_out,           // [N] 上游梯度
    const at::Tensor& log_probs,          // [T, N, C] 或 [N, T, C]
    const at::Tensor& targets,            // [N, S] 目标序列
    const at::Tensor& input_lengths,      // [N] 输入长度
    const at::Tensor& target_lengths,     // [N] 目标长度
    const at::Tensor& neg_log_likelihood, // [N] 负对数似然
    const at::Tensor& log_alpha,          // [N, T, 2 * S + 1] 前向概率
    int64_t blank,                        // 空白标签
    bool time_major                       // 是否时间维在前
) {
    auto grad_log_probs = at::zeros_like(log_probs);
    auto grad_out_a = grad_out.accessor<scalar_t, 1>();
    auto log_probs_a = log_probs.accessor<scalar_t, 3>();
    auto targets_a = targets.accessor<target_t, 2>();
    auto input_lengths_a = input_lengths.accessor<int64_t, 1>();
    auto target_lengths_a = target_lengths.accessor<int64_t, 1>();
    auto neg_nll_a = neg_log_likelihood.accessor<scalar_t, 1>();

    // 判断 log_probs 的形状
    int64_t batch_size = time_major ? log_probs.size(1) : log_probs.size(0);
    
    at::parallel_for(0, batch_size, 0, [&](int64_t start, int64_t end) {
        for (int64_t n = start; n < end; n++) {
            int64_t T = input_lengths_a[n];
            int64_t S = target_lengths_a[n];
            if (T <= 0) continue;
            // 如果 loss 是无穷，跳过该样本，保持梯度为 0
            scalar_t nll_scalar = neg_nll_a[n];
            if (std::isinf(nll_scalar)) continue;
            at::Tensor sample_log_probs = time_major ? log_probs.select(1, n).contiguous() : log_probs[n].contiguous();
            at::Tensor sample_targets = targets.select(0, n);
            at::Tensor sample_log_alpha = log_alpha.select(0, n);
            scalar_t grad_scalar = grad_out_a[n];
            // 调用单样本后向
            at::Tensor grad_single = ctc_loss_backward_single<scalar_t,target_t>(
                grad_scalar,
                sample_log_probs,
                sample_targets,
                T, S,
                nll_scalar,
                sample_log_alpha,
                blank
            );
            // 同样只拷贝实际时间步 T 行梯度，避免与 grad_log_probs 全维度不匹配
            {
                int64_t Tn = T;
                // 根据 time_major 决定复制方向
                at::Tensor dst = time_major ? grad_log_probs.select(1, n).narrow(0, 0, Tn) : grad_log_probs[n].narrow(0, 0, Tn);
                auto src = grad_single.narrow(0, 0, Tn);
                dst.copy_(src);
            }
        }
    });
    return grad_log_probs;
}

} // namespace ctc_loss_impl


// ====== 自定义 Autograd Function，支持前向与反向 ======
class CTCLossFunction : 
// 定义一个 CTCLossFunction 的类，继承于 autograd::Function ，并将自己作为模板参数传入
public torch::autograd::Function<CTCLossFunction> {
// 继承后可以重载两个静态函数 forward 和 backward ，从而在前向计算和反向求导时，插入 CTC 实现 
public:
    // 前向：计算 loss，并保存需要的中间值用于反向
    static torch::Tensor forward(
        torch::autograd::AutogradContext *ctx,
        const torch::Tensor &log_probs,
        const torch::Tensor &targets,
        const torch::Tensor &input_lengths,
        const torch::Tensor &target_lengths,
        int64_t blank,
        bool time_major) {
        
        // 调用手写的前向算法
        torch::Tensor neg_nll, log_alpha;
        AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_forward", [&]() {
            if (targets.scalar_type() == at::kLong) {
                std::tie(neg_nll, log_alpha) = ctc_loss_impl::ctc_loss_forward_impl<scalar_t, int64_t>(
                    log_probs, targets, input_lengths, target_lengths, blank, time_major);
            } else {
                std::tie(neg_nll, log_alpha) = ctc_loss_impl::ctc_loss_forward_impl<scalar_t, int32_t>(
                    log_probs, targets, input_lengths, target_lengths, blank, time_major);
            }
        });
        
        // ctx 是用于在 forward 和 backward 之间传递信息的容器
        // save_for_backward(...)：把后向计算需要的张量存起来，PyTorch 会在执行反向时把它们还原。
        // 保存用于 backward
        ctx->save_for_backward({log_probs, targets, input_lengths, target_lengths, neg_nll, log_alpha});
        ctx->saved_data["blank"] = blank;
        ctx->saved_data["time_major"] = time_major;
        return neg_nll;
    }

    // 反向：给定 grad_output, 实现 CTC Loss 的梯度计算
    // grad_outputs 是由 PyTorch 的 Autograd 引擎在反向传播时自动填充并传给定义的 backward 函数
    // 不需要也不能在外部显式传入
    // grad_outputs 是一个 tensor_list，它包含了对 forward 返回的每个 Tensor 的上游梯度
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
        bool time_major = ctx->saved_data["time_major"].toBool();
        torch::Tensor grad_out = grad_outputs[0];
        
        // 🔥 调用手写的后向算法
        torch::Tensor grad_log_probs;
        AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_backward", [&]() {
            if (targets.scalar_type() == at::kLong) {
                grad_log_probs = ctc_loss_impl::ctc_loss_backward_impl<scalar_t, int64_t>(
                    grad_out, log_probs, targets, input_lengths, target_lengths,
                    neg_nll, log_alpha, blank, time_major);
            } else {
                grad_log_probs = ctc_loss_impl::ctc_loss_backward_impl<scalar_t, int32_t>(
                    grad_out, log_probs, targets, input_lengths, target_lengths,
                    neg_nll, log_alpha, blank, time_major);
            }
        });
        
        // 返回梯度
        // 返回列表的长度和 forward 接受的输入参数数目一一对应。
        // 除了第一个 grad_log_probs（我们实际计算出的梯度）之外，其它输入（如 targets、input_lengths、blank 等）在计算图里都不需要梯度，所以用空 Tensor() 占位。
        return {grad_log_probs, torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
        // 「当前节点对每个 forward 输入的梯度」，会继续往下传给更前面的算子
    }
};


// 调用 Autograd Function
torch::Tensor ctc_loss_complete(const torch::Tensor &log_probs,
                                const torch::Tensor &targets,
                                const torch::Tensor &input_lengths,
                                const torch::Tensor &target_lengths,
                                int64_t blank,
                                bool time_major) {
  return CTCLossFunction::apply(log_probs, targets, input_lengths, target_lengths, blank, time_major);
}
