/**
 * LossCTC.cpp Python 绑定包装器
 * 
 * 这个文件为 LossCTC.cpp 提供 Python 绑定，使其可以从 Python 调用
 * 基于实验3的结果，我们知道可以直接调用 at::native 函数
 */

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/native/Resize.h>
#include <ATen/Parallel.h>
#include <c10/util/irange.h>
#include <vector>

// 声明 LossCTC.cpp 中的 at::native 函数
// 这些函数在 LossCTC.cpp 中定义，可以直接调用
namespace at::native {
    // 前向传播函数
    std::tuple<at::Tensor, at::Tensor> ctc_loss_cpu(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        at::IntArrayRef input_lengths,
        at::IntArrayRef target_lengths,
        int64_t BLANK = 0,
        bool zero_infinity = false
    );
    
    // 反向传播函数
    at::Tensor ctc_loss_backward_cpu(
        const at::Tensor& grad,
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        at::IntArrayRef input_lengths,
        at::IntArrayRef target_lengths,
        const at::Tensor& neg_log_likelihood,
        const at::Tensor& log_alpha,
        int64_t BLANK = 0,
        bool zero_infinity = false
    );
    
    // 元信息函数（如果存在）
    std::tuple<at::Tensor, at::Tensor> ctc_loss_meta(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        at::IntArrayRef input_lengths,
        at::IntArrayRef target_lengths,
        int64_t BLANK = 0,
        bool zero_infinity = false
    );
}

// 包装函数：将 Python 友好的参数转换为 C++ 参数
std::tuple<at::Tensor, at::Tensor> ctc_loss_forward(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0,
    bool zero_infinity = false
) {
    // 转换 vector 为 IntArrayRef
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    // 调用 LossCTC.cpp 中的实现
    return at::native::ctc_loss_cpu(log_probs, targets, input_lengths_ref, target_lengths_ref, blank, zero_infinity);
}

at::Tensor ctc_loss_backward(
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
    // 转换 vector 为 IntArrayRef
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    // 调用 LossCTC.cpp 中的实现
    return at::native::ctc_loss_backward_cpu(grad, log_probs, targets, input_lengths_ref, target_lengths_ref,
                                             neg_log_likelihood, log_alpha, blank, zero_infinity);
}

// 高级包装函数：完整的前向+反向传播
class CTCLossFunction {
public:
    static std::tuple<at::Tensor, at::Tensor, at::Tensor> forward_and_prepare_backward(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        const std::vector<int64_t>& input_lengths,
        const std::vector<int64_t>& target_lengths,
        int64_t blank = 0,
        bool zero_infinity = false
    ) {
        // 前向传播
        auto [neg_log_likelihood, log_alpha] = ctc_loss_forward(
            log_probs, targets, input_lengths, target_lengths, blank, zero_infinity
        );
        
        return std::make_tuple(neg_log_likelihood, log_alpha, log_probs);
    }
};

// Python 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "LossCTC.cpp Python Bindings - Direct access to optimized CTC loss implementation";
    
    // 基础函数绑定
    m.def("ctc_loss_forward", &ctc_loss_forward,
          "CTC Loss forward pass using LossCTC.cpp implementation",
          py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    m.def("ctc_loss_backward", &ctc_loss_backward,
          "CTC Loss backward pass using LossCTC.cpp implementation",
          py::arg("grad"), py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("neg_log_likelihood"), py::arg("log_alpha"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    // 高级函数绑定
    m.def("forward_and_prepare_backward", &CTCLossFunction::forward_and_prepare_backward,
          "CTC Loss forward pass with backward preparation",
          py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    // 直接绑定原始 at::native 函数（高级用户）
    m.def("native_ctc_loss_cpu", [](
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        const std::vector<int64_t>& input_lengths,
        const std::vector<int64_t>& target_lengths,
        int64_t blank = 0,
        bool zero_infinity = false
    ) {
        at::IntArrayRef il(input_lengths.data(), input_lengths.size());
        at::IntArrayRef tl(target_lengths.data(), target_lengths.size());
        return at::native::ctc_loss_cpu(log_probs, targets, il, tl, blank, zero_infinity);
    }, "Direct access to at::native::ctc_loss_cpu from LossCTC.cpp");
    
    // 元信息
    m.attr("__version__") = "1.0.0";
    m.attr("__author__") = "Based on LossCTC.cpp implementation";
}
