/**
 * 实验 1: 尝试直接调用 at::native 命名空间中的函数
 * 预期结果: 编译失败 - 链接时找不到符号
 */

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>

// 尝试声明 LossCTC.cpp 中 at::native 命名空间的函数
// 这些函数在 LossCTC.cpp 中确实存在，但不会被导出
namespace at::native {
    // 声明来自 LossCTC.cpp 的函数
    std::tuple<at::Tensor, at::Tensor> ctc_loss_cpu(
        const at::Tensor& log_probs, 
        const at::Tensor& targets, 
        at::IntArrayRef input_lengths, 
        at::IntArrayRef target_lengths, 
        int64_t BLANK, 
        bool zero_infinity
    );
    
    at::Tensor ctc_loss_backward_cpu(
        const at::Tensor& grad, 
        const at::Tensor& log_probs, 
        const at::Tensor& targets, 
        at::IntArrayRef input_lengths, 
        at::IntArrayRef target_lengths,
        const at::Tensor& neg_log_likelihood, 
        const at::Tensor& log_alpha, 
        int64_t BLANK, 
        bool zero_infinity
    );
    
    std::tuple<at::Tensor, at::Tensor> ctc_loss_meta(
        const at::Tensor& log_probs, 
        const at::Tensor& targets, 
        at::IntArrayRef input_lengths, 
        at::IntArrayRef target_lengths, 
        int64_t BLANK, 
        bool zero_infinity
    );
}

// 尝试创建包装器直接调用 at::native 函数
std::tuple<at::Tensor, at::Tensor> test_native_ctc_loss(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0,
    bool zero_infinity = false
) {
    // 转换参数类型
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    // ❌ 这里会在链接时失败 - 找不到 at::native::ctc_loss_cpu 符号
    return at::native::ctc_loss_cpu(
        log_probs, targets, input_lengths_ref, target_lengths_ref, blank, zero_infinity
    );
}

at::Tensor test_native_ctc_backward(
    const at::Tensor& grad,
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    const at::Tensor& neg_log_likelihood,
    const at::Tensor& log_alpha,
    int64_t blank = 0,
    bool zero_infinity = false
) {
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    // ❌ 这里也会在链接时失败
    return at::native::ctc_loss_backward_cpu(
        grad, log_probs, targets, input_lengths_ref, target_lengths_ref,
        neg_log_likelihood, log_alpha, blank, zero_infinity
    );
}

// Python 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "实验1: 尝试直接调用 at::native 函数 (预期失败)";
    
    m.def("test_native_ctc_loss", &test_native_ctc_loss,
          "尝试直接调用 at::native::ctc_loss_cpu",
          py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    m.def("test_native_ctc_backward", &test_native_ctc_backward,
          "尝试直接调用 at::native::ctc_loss_backward_cpu",
          py::arg("grad"), py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("neg_log_likelihood"), py::arg("log_alpha"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
}
