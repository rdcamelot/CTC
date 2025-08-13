/**
 * 实验 3: 测试自定义 at::native 函数是否可以被绑定调用
 * 目的: 验证是否只有官方导出的函数能调用，还是所有 at::native 函数都能调用
 */

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <vector>

// 实验 3A: 在 at::native 命名空间中定义全新的自定义函数
namespace at::native {
    // 这是一个简单的自定义函数，PyTorch 官方绝对没有导出
    at::Tensor custom_add_native(const at::Tensor& a, const at::Tensor& b) {
        return a + b + 1;  // 简单的加法 + 1
    }
    
    // 另一个更复杂的自定义函数
    at::Tensor custom_multiply_native(const at::Tensor& input, double factor) {
        return input * factor + 10;  // 乘法 + 10
    }
    
    // 测试返回 tuple 的函数
    std::tuple<at::Tensor, at::Tensor> custom_split_native(const at::Tensor& input) {
        auto half_size = input.size(0) / 2;
        auto first_half = input.slice(0, 0, half_size);
        auto second_half = input.slice(0, half_size, input.size(0));
        return std::make_tuple(first_half, second_half);
    }
}

// 实验 3B: 不在 at::native 命名空间，普通的自定义函数作为对比
at::Tensor custom_add_regular(const at::Tensor& a, const at::Tensor& b) {
    return a + b + 2;  // 简单的加法 + 2
}

at::Tensor test_custom_native_add(const at::Tensor& a, const at::Tensor& b) {
    std::cout << "Calling at::native::custom_add_native" << std::endl;
    return at::native::custom_add_native(a, b);
}

at::Tensor test_custom_native_multiply(const at::Tensor& input, double factor) {
    std::cout << "Calling at::native::custom_multiply_native" << std::endl;
    return at::native::custom_multiply_native(input, factor);
}

std::tuple<at::Tensor, at::Tensor> test_custom_native_split(const at::Tensor& input) {
    std::cout << "Calling at::native::custom_split_native" << std::endl;
    return at::native::custom_split_native(input);
}

at::Tensor test_regular_add(const at::Tensor& a, const at::Tensor& b) {
    std::cout << "Calling custom_add_regular (non-native)" << std::endl;
    return custom_add_regular(a, b);
}

// Python 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Experiment 3: Test custom at::native functions";
    
    // 绑定自定义的 at::native 函数
    m.def("test_custom_native_add", &test_custom_native_add,
          "Test custom at::native::custom_add_native function",
          py::arg("a"), py::arg("b"));
    
    m.def("test_custom_native_multiply", &test_custom_native_multiply,
          "Test custom at::native::custom_multiply_native function",
          py::arg("input"), py::arg("factor"));
    
    m.def("test_custom_native_split", &test_custom_native_split,
          "Test custom at::native::custom_split_native function",
          py::arg("input"));
    
    // 绑定普通的自定义函数作为对比
    m.def("test_regular_add", &test_regular_add,
          "Test regular custom function (not in native namespace)",
          py::arg("a"), py::arg("b"));
    
    // 直接绑定 at::native 函数（不通过包装器）
    m.def("direct_custom_native_add", &at::native::custom_add_native,
          "Direct binding of at::native function",
          py::arg("a"), py::arg("b"));
}
