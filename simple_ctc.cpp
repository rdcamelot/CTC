// 简化版的 CTC Loss 实现
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <algorithm>
#include <limits>
#include <vector>

using namespace at;

namespace ctc_loss_impl {

// 简化的CTC Loss前向实现
Tensor ctc_loss_forward(
    const Tensor& log_probs,
    const Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank
) {
    // log_probs: [T, N, C] - T时间步，N批次，C类别数
    // targets: [N, S] - N批次，S最大序列长度
    
    auto options = log_probs.options();
    int64_t T = log_probs.size(0);  // 时间步数
    int64_t N = log_probs.size(1);  // 批次大小
    int64_t C = log_probs.size(2);  // 类别数
    
    TORCH_CHECK(input_lengths.size() == N, "input_lengths size must equal batch size");
    TORCH_CHECK(target_lengths.size() == N, "target_lengths size must equal batch size");
    
    // 输出张量
    Tensor losses = torch::full({N}, 0.0, options);
    
    // 为每个批次计算CTC loss
    AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_forward", [&] {
        auto log_probs_a = log_probs.accessor<scalar_t, 3>();
        auto targets_a = targets.accessor<int64_t, 2>();
        auto losses_a = losses.accessor<scalar_t, 1>();
        
        for (int64_t n = 0; n < N; n++) {
            int64_t input_len = input_lengths[n];
            int64_t target_len = target_lengths[n];
            
            if (target_len == 0) {
                // 空目标序列的损失为0
                losses_a[n] = 0.0;
                continue;
            }
            
            // 扩展目标序列 (插入空白符)
            std::vector<int64_t> extended_targets;
            extended_targets.push_back(blank);
            for (int64_t i = 0; i < target_len; i++) {
                extended_targets.push_back(targets_a[n][i]);
                extended_targets.push_back(blank);
            }
            int64_t S = extended_targets.size();
            
            // 动态规划表
            std::vector<std::vector<scalar_t>> alpha(input_len, std::vector<scalar_t>(S, -std::numeric_limits<scalar_t>::infinity()));
            
            // 初始化
            alpha[0][0] = log_probs_a[0][n][extended_targets[0]];
            if (S > 1) {
                alpha[0][1] = log_probs_a[0][n][extended_targets[1]];
            }
            
            // 前向传播
            for (int64_t t = 1; t < input_len; t++) {
                for (int64_t s = 0; s < S; s++) {
                    scalar_t sum = -std::numeric_limits<scalar_t>::infinity();
                    
                    // 来自前一个状态
                    if (s >= 0) {
                        sum = std::max(sum, alpha[t-1][s]);
                    }
                    
                    // 来自前一个状态(跳过当前状态)
                    if (s >= 1) {
                        sum = std::max(sum, alpha[t-1][s-1]);
                    }
                    
                    // 来自前两个状态(跳过重复字符)
                    if (s >= 2 && extended_targets[s] != extended_targets[s-2]) {
                        sum = std::max(sum, alpha[t-1][s-2]);
                    }
                    
                    if (sum != -std::numeric_limits<scalar_t>::infinity()) {
                        alpha[t][s] = sum + log_probs_a[t][n][extended_targets[s]];
                    }
                }
            }
            
            // 计算最终损失
            scalar_t final_score = -std::numeric_limits<scalar_t>::infinity();
            if (S >= 1) {
                final_score = std::max(final_score, alpha[input_len-1][S-1]);
            }
            if (S >= 2) {
                final_score = std::max(final_score, alpha[input_len-1][S-2]);
            }
            
            losses_a[n] = -final_score;  // 负对数似然
        }
    });
    
    return losses;
}

} // namespace ctc_loss_impl

// Python绑定的包装函数
Tensor ctc_loss_simple(
    const Tensor& log_probs,
    const Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0
) {
    return ctc_loss_impl::ctc_loss_forward(log_probs, targets, input_lengths, target_lengths, blank);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Simple CTC Loss implementation";
    m.def("ctc_loss", &ctc_loss_simple, "Simple CTC Loss function",
          py::arg("log_probs"), py::arg("targets"), 
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0);
}
