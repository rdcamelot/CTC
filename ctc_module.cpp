#include <torch/extension.h>
#include <ATen/ATen.h>

// 声明在 LossCTC.cpp 中实现的主要函数
// 这些函数位于 at::native 命名空间中
namespace at::native {
    // CPU版本的CTC loss - 接受IntArrayRef参数
    std::tuple<at::Tensor, at::Tensor> ctc_loss_cpu(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        at::IntArrayRef input_lengths,
        at::IntArrayRef target_lengths,
        int64_t BLANK,
        bool zero_infinity
    );

    // CPU版本的CTC loss backward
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

    // 接受Tensor版本的CTC loss
    std::tuple<at::Tensor, at::Tensor> ctc_loss_tensor(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        const at::Tensor& input_lengths,
        const at::Tensor& target_lengths,
        int64_t BLANK,
        bool zero_infinity
    );

    // 接受Tensor版本的CTC loss backward
    at::Tensor ctc_loss_backward_tensor(
        const at::Tensor& grad,
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        const at::Tensor& input_lengths,
        const at::Tensor& target_lengths,
        const at::Tensor& neg_log_likelihood,
        const at::Tensor& log_alpha,
        int64_t BLANK,
        bool zero_infinity
    );

    // 归约版本 - 接受reduction参数
    at::Tensor ctc_loss(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        at::IntArrayRef input_lengths,
        at::IntArrayRef target_lengths,
        int64_t BLANK,
        int64_t reduction,
        bool zero_infinity
    );

    at::Tensor ctc_loss(
        const at::Tensor& log_probs,
        const at::Tensor& targets,
        const at::Tensor& input_lengths,
        const at::Tensor& target_lengths,
        int64_t BLANK,
        int64_t reduction,
        bool zero_infinity
    );
}

// Python绑定的包装函数
std::tuple<at::Tensor, at::Tensor> ctc_loss_cpu_wrapper(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0,
    bool zero_infinity = false
) {
    // 将 std::vector 转换为 IntArrayRef
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    return at::native::ctc_loss_cpu(
        log_probs, targets, input_lengths_ref, target_lengths_ref,
        blank, zero_infinity
    );
}

std::tuple<at::Tensor, at::Tensor> ctc_loss_tensor_wrapper(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const at::Tensor& input_lengths,
    const at::Tensor& target_lengths,
    int64_t blank = 0,
    bool zero_infinity = false
) {
    return at::native::ctc_loss_tensor(
        log_probs, targets, input_lengths, target_lengths,
        blank, zero_infinity
    );
}

at::Tensor ctc_loss_wrapper(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0,
    int64_t reduction = 1,  // 1 表示 mean reduction
    bool zero_infinity = false
) {
    // 将 std::vector 转换为 IntArrayRef
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    return at::native::ctc_loss(
        log_probs, targets, input_lengths_ref, target_lengths_ref,
        blank, reduction, zero_infinity
    );
}

at::Tensor ctc_loss_tensor_final_wrapper(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const at::Tensor& input_lengths,
    const at::Tensor& target_lengths,
    int64_t blank = 0,
    int64_t reduction = 1,
    bool zero_infinity = false
) {
    return at::native::ctc_loss(
        log_probs, targets, input_lengths, target_lengths,
        blank, reduction, zero_infinity
    );
}

at::Tensor ctc_loss_backward_wrapper(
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
    
    return at::native::ctc_loss_backward_cpu(
        grad, log_probs, targets, input_lengths_ref, target_lengths_ref,
        neg_log_likelihood, log_alpha, blank, zero_infinity
    );
}

// Python模块绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "CTC Loss CPU implementation";
    
    // 返回loss和log_alpha的版本
    m.def("ctc_loss_cpu", &ctc_loss_cpu_wrapper, "CTC Loss CPU function (returns loss and log_alpha)",
          py::arg("log_probs"), py::arg("targets"), 
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    // 接受tensor参数的版本
    m.def("ctc_loss_tensor", &ctc_loss_tensor_wrapper, "CTC Loss function with tensor lengths",
          py::arg("log_probs"), py::arg("targets"), 
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    // 返回最终loss的版本
    m.def("ctc_loss", &ctc_loss_wrapper, "CTC Loss function (returns final loss)",
          py::arg("log_probs"), py::arg("targets"), 
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("reduction") = 1, 
          py::arg("zero_infinity") = false);
    
    // 接受tensor参数并返回最终loss的版本
    m.def("ctc_loss_final", &ctc_loss_tensor_final_wrapper, "CTC Loss function with tensor lengths (returns final loss)",
          py::arg("log_probs"), py::arg("targets"), 
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("reduction") = 1, 
          py::arg("zero_infinity") = false);
    
    // backward函数
    m.def("ctc_loss_backward", &ctc_loss_backward_wrapper, "CTC Loss backward function",
          py::arg("grad"), py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("neg_log_likelihood"), py::arg("log_alpha"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
}
