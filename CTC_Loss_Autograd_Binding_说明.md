# 自定义 CTC Loss 扩展的 Autograd 绑定原理说明

在前面我们已经将完整的 CTC Loss 前向算法封装到 `ctc_loss_complete.cpp` 中，并通过 `ctc_ext.cpp` 将其编译成 Python 扩展模块。但目前的实现只支持前向计算（forward），并没有注册反向传播（backward），因此在 Python 侧调用时，Autograd 图被截断，无法自动计算梯度。

## 一、为什么需要自定义 Autograd Function

- **断链问题**：我们在 C++ 里把中间数据拷贝到 `std::vector`，循环计算一个标量后再返回 `at::Tensor`，这部分操作完全脱离了 `torch::autograd` 的跟踪机制。
- **丢失梯度**：默认情况下，只有用 PyTorch 官方 API（如 `at::_ctc_loss`、`F.ctc_loss`）才会自动注册前后向逻辑；我们自己的纯 C++ 实现并不在 Autograd Dispatcher 中。

因此，想让自定义的前向计算也能自动产生梯度，**必须**自己实现一个 `torch::autograd::Function`，在其：

1. `static forward()` 中做前向计算，并保存必要的中间变量到 `ctx`；
2. `static backward()` 中实现对应的 CTC Loss 后向算法，生成对 `log_probs` 的梯度张量；
3. 在 C++ 接口里调用 `CTCLossFunction::apply(...)`，由 PyTorch 自动将前后向串联。

## 二、Autograd Function 的绑定流程

1. **定义 Function**
   ```cpp
   class CTCLossFunction : public torch::autograd::Function<CTCLossFunction> {
   public:
     // forward: 接收输入、计算 loss 并返回
     static Tensor forward(AutogradContext *ctx,
                           const Tensor &log_probs,
                           const Tensor &targets,
                           const Tensor &input_lengths,
                           const Tensor &target_lengths,
                           int64_t blank,
                           bool time_major) {
       // 1) 调用已有前向算法
       Tensor loss = ctc_loss_impl::ctc_loss_batch_impl<scalar_t,target_t>(...);
       // 2) 保存中间数据（如 log_alpha、extended targets 等）
       ctx->save_for_backward({log_probs, targets, input_lengths, target_lengths});
       ctx->saved_data["blank"] = blank;
       ctx->saved_data["time_major"] = time_major;
       return loss;
     }

     // backward: 接收上游梯度，计算输入梯度
     static tensor_list backward(AutogradContext *ctx,
                                 tensor_list grad_outputs) {
       // 1) 从 ctx 获取保存的变量或 data
       auto saved = ctx->get_saved_variables();
       int64_t blank = ctx->saved_data["blank"].toInt();
       bool time_major = ctx->saved_data["time_major"].toBool();
       // 2) grad_outputs[0] 是 dL/doutput
       Tensor grad_out = grad_outputs[0];
       // 3) 调用自定义 CTC backward 算法，计算 dL/dlog_probs
       Tensor grad_log_probs = /* 实现后向 DP 计算 */;
       // 4) 返回对各输入的梯度，其他不需要梯度返回空Tensor
       return {grad_log_probs, Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
     }
   };
   ```

2. **替换入口函数**
   ```cpp
   Tensor ctc_loss_complete(const Tensor &log_probs,
                             const Tensor &targets,
                             const Tensor &input_lengths,
                             const Tensor &target_lengths,
                             int64_t blank,
                             bool time_major) {
     return CTCLossFunction::apply(
         log_probs, targets, input_lengths, target_lengths, blank, time_major);
   }
   ```

3. **Wrapper 绑定** 在 `ctc_ext.cpp` 中仍使用：
   ```cpp
   m.def("ctc_loss", &ctc_loss_complete, ...);
   ```
   不再需要手工管理 backward；Autograd Dispatcher 会自动串联。

## 三、为什么不调用内部 `_ctc_loss_backward_native`

- **模块隔离**：我们希望算法全部在 `ctc_loss_complete.cpp` 中维护，避免依赖私有符号。如此，修改 forward 算法后，backward 逻辑也在同一文件中同步更新。  
- **未来可扩展**：自定义的 backward 算法可以与 forward 保持一致，方便调试、验证中间梯度数据。  
- **兼容性**：内部原语可能随 PyTorch 版本变动而重构，自己实现可保证与自定义 forward 对齐。

## 四、功能差异与注意点

| 特性            | PyTorch 内置 CTC Loss    | 自定义实现                   |
| --------------- | ------------------------ | ---------------------------- |
| 前向算法        | 最优化实现、C/CUDA 内核   | C++纯实现，可能性能略低      |
| 后向算法        | 内部 primitive           | 自定义 DP 实现               |
| Autograd 支持   | 原生自动注册             | 需通过 Autograd Function     |
| GPU 支持        | CPU/GPU                  | 当前仅实现 CPU               |
| Reduction/zero  | 支持多种                 | 可自行添加                   |

**注意**：自定义版本要自行保证 forward/backward 数值一致性，以及在 GPU 或多线程环境下的正确性。  

---

_作者：GitHub Copilot_
