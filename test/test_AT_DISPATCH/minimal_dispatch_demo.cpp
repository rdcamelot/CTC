/**
 * 最小 AT_DISPATCH_FLOATING_TYPES 示例
 * 证明该宏在独立 C++ 扩展中完全可用
 * 作者: GitHub Copilot
 * 日期: 2025-08-14
 */

#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <vector>

// 🔥 模板函数：演示 scalar_t 类型分发
template<typename scalar_t>
torch::Tensor simple_operation_impl(const torch::Tensor& input) {
    // 获取数据访问器
    auto input_a = input.accessor<scalar_t, 1>();
    
    // 创建输出张量
    auto output = torch::zeros_like(input);
    auto output_a = output.accessor<scalar_t, 1>();
    
    // 简单的数学运算：output[i] = input[i]^2 + 2*input[i] + 1
    for (int64_t i = 0; i < input.size(0); ++i) {
        scalar_t x = input_a[i];
        output_a[i] = x * x + 2 * x + 1;
    }
    
    return output;
}

// 🎯 使用 AT_DISPATCH_FLOATING_TYPES 的主函数
torch::Tensor simple_operation(const torch::Tensor& input) {
    // 检查输入是一维张量
    TORCH_CHECK(input.dim() == 1, "Input must be 1-dimensional");
    
    // 🔥 关键：AT_DISPATCH_FLOATING_TYPES 宏分发
    torch::Tensor result;
    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "simple_operation", [&]() {
        result = simple_operation_impl<scalar_t>(input);
    });
    // 假设 input 是 float 张量
    // torch::Tensor input = torch::randn({5}, torch::kFloat);

    // 1. input.scalar_type() 返回 torch::kFloat
    // 2. 宏检测到是 float 类型
    // 3. 自动定义 scalar_t = float
    // 4. 调用 simple_operation_impl<float>(input)
        
    return result;
}

// 🧮 展示更复杂的类型分发：支持不同精度的矩阵运算
template<typename scalar_t>
torch::Tensor matrix_multiply_impl(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.size(1) == b.size(0), "Matrix dimensions must match");
    
    int64_t m = a.size(0);
    int64_t k = a.size(1);
    int64_t n = b.size(1);
    
    auto result = torch::zeros({m, n}, a.options());
    
    auto a_a = a.accessor<scalar_t, 2>();
    auto b_a = b.accessor<scalar_t, 2>();
    auto result_a = result.accessor<scalar_t, 2>();
    
    // 简单的矩阵乘法实现
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            scalar_t sum = 0;
            for (int64_t l = 0; l < k; ++l) {
                sum += a_a[i][l] * b_a[l][j];
            }
            result_a[i][j] = sum;
        }
    }
    
    return result;
}

torch::Tensor matrix_multiply(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "Inputs must be 2-dimensional");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "Input types must match");
    
    torch::Tensor result;
    AT_DISPATCH_FLOATING_TYPES(a.scalar_type(), "matrix_multiply", [&]() {
        result = matrix_multiply_impl<scalar_t>(a, b);
    });
    
    return result;
}

// 🎲 展示条件类型分发：根据类型执行不同算法
torch::Tensor precision_aware_operation(const torch::Tensor& input) {
    torch::Tensor result;
    
    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "precision_aware_operation", [&]() {
        if constexpr (std::is_same_v<scalar_t, float>) {
            // float (32位) 使用简单算法
            result = input * 2.0f + 1.0f;
        } else if constexpr (std::is_same_v<scalar_t, double>) {
            // double (64位) 使用高精度算法
            result = torch::sin(input) + torch::cos(input);
        } else {
            // 其他类型的默认处理
            result = input.clone();
        }
    });
    
    return result;
}

// 📊 类型信息查询函数
std::string get_tensor_type_info(const torch::Tensor& tensor) {
    std::string info;
    
    AT_DISPATCH_FLOATING_TYPES(tensor.scalar_type(), "get_tensor_type_info", [&]() {
        info = "Type: " + std::string(typeid(scalar_t).name()) + 
               ", Size: " + std::to_string(sizeof(scalar_t)) + " bytes";
    });
    
    return info;
}

// 🔧 验证 AT_DISPATCH 是否正确工作的测试函数
std::vector<std::string> test_dispatch_types() {
    std::vector<std::string> results;
    
    // 测试 float
    auto float_tensor = torch::randn({3}, torch::kFloat);
    results.push_back("Float: " + get_tensor_type_info(float_tensor));
    
    // 测试 double  
    auto double_tensor = torch::randn({3}, torch::kDouble);
    results.push_back("Double: " + get_tensor_type_info(double_tensor));
    
    return results;
}

// 🚀 Python 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Minimal AT_DISPATCH_FLOATING_TYPES demonstration";
    
    // 基础运算
    m.def("simple_operation", &simple_operation, 
          "Simple mathematical operation with type dispatch",
          py::arg("input"));
    
    // 矩阵运算
    m.def("matrix_multiply", &matrix_multiply,
          "Matrix multiplication with type dispatch", 
          py::arg("a"), py::arg("b"));
    
    // 精度感知运算
    m.def("precision_aware_operation", &precision_aware_operation,
          "Operation that behaves differently based on precision",
          py::arg("input"));
    
    // 类型信息查询
    m.def("get_type_info", &get_tensor_type_info,
          "Get detailed type information",
          py::arg("tensor"));
    
    // 类型分发测试
    m.def("test_dispatch", &test_dispatch_types,
          "Test AT_DISPATCH_FLOATING_TYPES functionality");
}
