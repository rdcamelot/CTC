#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/Dispatch.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>
#include <ATen/core/Tensor.h>         
#include <ATen/core/ScalarType.h> 

using namespace at;

namespace ctc_loss_impl {
    namespace {

        // 获取扩展序列 idx 对应的元素
        template<typename target_t>
        int64_t get_target_prime(target_t* target, int64_t offset, int64_t stride, int64_t idx, int64_t BLANK) {
            if (idx % 2 == 0) {
                return BLANK;
            } else {
                return target[offset + stride * (idx / 2)];
            }
        }

        // 分配空间
        template<typename scalar_t, ScalarType target_scalar_type>
        std::tuple<Tensor, Tensor, size_t, std::vector<int64_t>> ctc_loss_allocate_outputs(const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths, int64_t BLANK) {
            CheckedFrom c = "ctc_loss_allocate_outputs";  // 用于构造错误信息上下文
            auto log_probs_arg = TensorArg(log_probs, "log_probs", 1);   // 参数检查包装
            auto targets_arg = TensorArg(targets, "targets", 2);
            checkScalarType(c, targets_arg, target_scalar_type);           // 检查 targets 标量类型是否符合模板参数
            checkDim(c, log_probs_arg, 3);                                // 检查 log_probs 必须为 3 维
            checkDimRange(c, targets_arg, 1, 3);                          // 检查 targets 维度范围为 1 或 2 或 3

            int64_t batch_size = log_probs.size(1);
            int64_t num_labels = log_probs.size(2);
            TORCH_CHECK((0 <= BLANK) && (BLANK < num_labels), "blank must be in label range");
            TORCH_CHECK((int64_t) input_lengths.size() == batch_size, "input_lengths must be of size batch_size");
            TORCH_CHECK((int64_t) target_lengths.size() == batch_size, "target_lengths must be of size batch_size");

            size_t tg_target_stride = 0;
            int64_t max_target_length = 0;
            std::vector<int64_t> tg_batch_offsets(batch_size);
            if (targets.dim() == 1) { // concatenated targets
                // 一维拼接形式: targets 长度为所有标签之和，逐批计算偏移
                int64_t pos = 0;
                for (const auto i : c10::irange(batch_size)) {
                TORCH_CHECK(target_lengths[i] >= 0, "target_lengths must be non-negative");
                tg_batch_offsets[i] = pos;
                pos += target_lengths[i];
                max_target_length = std::max(max_target_length, target_lengths[i]);
                }
                tg_target_stride = targets.stride(0);           // 一维跨步
                checkSize(c, targets_arg, 0, pos);               // 检查 targets 长度匹配总标签数
            }
            else { // batch x max_target_length
                // 二维形式: 每批次固定最大标签长度，可能有填充
                int64_t tg_batch_stride = targets.stride(0);
                for (const auto i : c10::irange(batch_size)) {
                TORCH_CHECK(target_lengths[i] >= 0, "target_lengths must be non-negative");
                tg_batch_offsets[i] = i * tg_batch_stride;
                max_target_length = std::max(max_target_length, target_lengths[i]);
                }
                tg_target_stride = targets.stride(1);           // 二维跨步
                checkSize(c, targets_arg, 0, batch_size);       // 检查 batch 维度
                TORCH_CHECK(targets.size(1) >= max_target_length, "targets dimension 1 must cover max_target_length");
            }
            int64_t max_input_length = log_probs.size(0);
            for (const auto b : c10::irange(batch_size)) {
                TORCH_CHECK(input_lengths[b] >= 0 && input_lengths[b] <= max_input_length,
                "input_lengths entries must be in [0, max_input_length]");
            }

            // 为前向递推分配空间: alpha 张量形状为 (batch_size, time, 2*max_target_length+1)
            Tensor log_alpha = at::empty({batch_size, max_input_length, 2*max_target_length+1}, log_probs.options());
            // 为输出负对数似然分配空间: (batch_size)
            Tensor neg_log_likelihood = at::empty({batch_size}, log_probs.options());

            return std::make_tuple(neg_log_likelihood, log_alpha, tg_target_stride, tg_batch_offsets);
        }
        
    }
}