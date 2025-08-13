// ctc_ext.cpp: wrapper for custom CTC loss implementation
#include <torch/extension.h>
// 包含独立的算法实现文件
#include "ctc_loss_complete.cpp"

// 绑定独立实现的 ctc_loss_complete
// 在 ctc_loss_complete.cpp 中定义：
// at::Tensor ctc_loss_complete(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, bool)

// 用于验证调用的是自定义实现的版本号函数
int64_t lossctc_version() {
    return 100; // 自定义版本号，可在 LossCTC.cpp 修改后同步更新
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ctc_loss", &ctc_loss_complete,
        "Complete CTC loss implementation",
        py::arg("log_probs"), py::arg("targets"),
        py::arg("input_lengths"), py::arg("target_lengths"),
        py::arg("blank") = 0, py::arg("time_major") = true);
    // 可选：暴露低级工具函数
    m.def("log_add", [](double a, double b) { return ctc_loss_impl::log_add(a, b); },
        "Numerically stable log addition");
    // 验证自定义实现
    m.def("version", &lossctc_version, "Version of custom CTC Loss implementation");
}
