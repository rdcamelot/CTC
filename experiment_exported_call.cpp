/**
 * 实验 2: 使用真正导出的 at:: 函数
 * 预期结果: 编译成功 - 这些函数是 PyTorch 公开导出的
 */

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>

// 使用真正导出的 at:: 函数（这些在 PyTorch 中是公开的）
std::tuple<at::Tensor, at::Tensor> test_exported_ctc_loss(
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
    
    // ✅ 这个可以工作，因为 at::_ctc_loss 是导出的函数
    return at::_ctc_loss(
        log_probs, targets, input_lengths_ref, target_lengths_ref, blank, zero_infinity
    );
}

at::Tensor test_exported_ctc_backward(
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
    
    // ✅ 这个也可以工作
    return at::_ctc_loss_backward(
        grad, log_probs, targets, input_lengths_ref, target_lengths_ref,
        neg_log_likelihood, log_alpha, blank, zero_infinity
    );
}

// 测试更高级别的用户接口
at::Tensor test_user_level_ctc_loss(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const std::vector<int64_t>& input_lengths,
    const std::vector<int64_t>& target_lengths,
    int64_t blank = 0,
    int64_t reduction = 1,  // 0=none, 1=mean, 2=sum
    bool zero_infinity = false
) {
    // 转换参数
    at::IntArrayRef input_lengths_ref(input_lengths.data(), input_lengths.size());
    at::IntArrayRef target_lengths_ref(target_lengths.data(), target_lengths.size());
    
    // ✅ 使用用户级别的接口（相当于 torch.nn.functional.ctc_loss）
    return at::ctc_loss(
        log_probs, targets, input_lengths_ref, target_lengths_ref, 
        blank, reduction, zero_infinity
    );
}

// 测试 tensor 版本的接口
at::Tensor test_tensor_interface_ctc_loss(
    const at::Tensor& log_probs,
    const at::Tensor& targets,
    const at::Tensor& input_lengths,
    const at::Tensor& target_lengths,
    int64_t blank = 0,
    int64_t reduction = 1,
    bool zero_infinity = false
) {
    // ✅ 直接使用 tensor 版本的接口
    return at::ctc_loss(
        log_probs, targets, input_lengths, target_lengths, 
        blank, reduction, zero_infinity
    );
}

// 验证函数是否真的存在
void verify_exported_functions() {
    std::cout << "Verifying PyTorch exported CTC functions:\n";
    
    // 创建测试数据
    auto log_probs = at::randn({10, 2, 5}, at::dtype(at::kFloat));
    auto targets = at::randint(1, 5, {2, 3}, at::dtype(at::kLong));
    auto input_lengths = at::full({2}, 10, at::dtype(at::kLong));
    auto target_lengths = at::full({2}, 3, at::dtype(at::kLong));
    
    try {
        // 测试 at::_ctc_loss
        auto [loss, log_alpha] = at::_ctc_loss(
            log_probs, targets, {10, 10}, {3, 3}, 0, false
        );
        std::cout << "✅ at::_ctc_loss available\n";
        
        // 测试 at::ctc_loss
        auto user_loss = at::ctc_loss(
            log_probs, targets, {10, 10}, {3, 3}, 0, 1, false
        );
        std::cout << "✅ at::ctc_loss available\n";
        
        // 测试 tensor 版本
        auto tensor_loss = at::ctc_loss(
            log_probs, targets, input_lengths, target_lengths, 0, 1, false
        );
        std::cout << "✅ at::ctc_loss (tensor version) available\n";
        
    } catch (const std::exception& e) {
        std::cout << "❌ Error: " << e.what() << "\n";
    }
}

// Python 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Experiment 2: Using exported at:: functions (expected success)";
    
    m.def("test_exported_ctc_loss", &test_exported_ctc_loss,
          "Use at::_ctc_loss (exported function)",
          py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    m.def("test_exported_ctc_backward", &test_exported_ctc_backward,
          "Use at::_ctc_loss_backward (exported function)",
          py::arg("grad"), py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("neg_log_likelihood"), py::arg("log_alpha"),
          py::arg("blank") = 0, py::arg("zero_infinity") = false);
    
    m.def("test_user_level_ctc_loss", &test_user_level_ctc_loss,
          "Use at::ctc_loss (user level interface)",
          py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("reduction") = 1, py::arg("zero_infinity") = false);
    
    m.def("test_tensor_interface_ctc_loss", &test_tensor_interface_ctc_loss,
          "Use at::ctc_loss (tensor interface)",
          py::arg("log_probs"), py::arg("targets"),
          py::arg("input_lengths"), py::arg("target_lengths"),
          py::arg("blank") = 0, py::arg("reduction") = 1, py::arg("zero_infinity") = false);
    
    m.def("verify_exported_functions", &verify_exported_functions,
          "Verify exported functions availability");
}
