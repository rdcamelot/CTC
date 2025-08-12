# CTC Loss Call Graph and Overview
本文档给出 `LossCTC.cpp` 中各层次函数的调用关系，帮助快速定位和理解各接口及实现。

## 快速调用关系一览
```text
Tensor ctc_loss (Tensor lengths版)
  └─> ctc_loss_impl  (模板)
       ├─> at::_cudnn_ctc_loss  (cuDNN, loss+alpha)
       └─> at::_ctc_loss        (Native, loss+alpha)
             └─> ctc_loss_cpu    (IntArrayRef lengths版)
                  └─> ctc_loss_cpu_template<scalar_t, target_scalar_type>

Tensor ctc_loss (IntArrayRef lengths版)
  └─> at::native::ctc_loss (IntArrayRef 接口)
       └─> ctc_loss_impl  (模板，同上)
            ├─> at::_cudnn_ctc_loss  (cuDNN, loss+alpha)
            └─> at::_ctc_loss        (Native, loss+alpha)
                  └─> ctc_loss_cpu    (IntArrayRef lengths版)
                       └─> ctc_loss_cpu_template<scalar_t, target_scalar_type>

Dispatcher 注册算子:
  - at::_ctc_loss          ──> ctc_loss_cpu     (CPU 前向实现)
  - at::_cudnn_ctc_loss    ──> cuDNN CTC Loss  (GPU/cuDNN 实现)
  - at::_ctc_loss_backward ──> ctc_loss_backward_cpu (CPU 反向实现)
```

---

## 1. Public Tensor Interface: `ctc_loss`

### Signature
```cpp
Tensor ctc_loss(
    const Tensor& log_probs,
    const Tensor& targets,
    const Tensor& input_lengths,   // Tensor
    const Tensor& target_lengths,  // Tensor
    int64_t BLANK,
    int64_t reduction,
    bool zero_infinity
);
```

- 位于 `at::native` 名称空间中。
- 处理场景：Python/LibTorch 层调用，所有长度以 `Tensor` 形式传入。
- 跳转:
  - 如果满足 **TensorSubclass** 或 **cuDNN** 条件，调用通用模板<br>  ➔ [`ctc_loss_impl`](#2-ctc_loss_impl-template)
  - 否则走快速路径，将 `Tensor`→`IntArrayRef`<br>  ➔ [`at::native::ctc_loss(IntArrayRef)`](#3-native-ctc_loss-intarrayref)

---

## 2. 通用模板：`ctc_loss_impl`

### Signature
```cpp
template <typename LengthsType>
Tensor ctc_loss_impl(
    const Tensor& log_probs_,
    const Tensor& targets,
    LengthsType input_lengths,
    LengthsType target_lengths,
    int64_t BLANK,
    int64_t reduction,
    bool zero_infinity
);
```

- 处理 batched/single、cuDNN/native 路径选择、`zero_infinity`、以及 `reduction`。
- 跳转:
  - **cuDNN** 路径 ➔ `at::_cudnn_ctc_loss`<br>  ➔ [cuDNN 实现](#cuDNN-CTC-Loss)
  - **native** 路径 ➔ `at::_ctc_loss`<br>  ➔ [注册算子](#4-dispatcher-registered-ops)
- 归约处理：`reduction == Mean`/`Sum`/`None`

---

## 3. IntArrayRef 接口：`at::native::ctc_loss(IntArrayRef)`

### Signature
```cpp
Tensor ctc_loss(
    const Tensor& log_probs,      // [T,C] 或 [B,T,C]
    const Tensor& targets,
    IntArrayRef input_lengths,    // 原始数组视图
    IntArrayRef target_lengths,
    int64_t BLANK,
    int64_t reduction,
    bool zero_infinity
);
```

- 将长度以 `IntArrayRef` (指针+长度) 形式传入。
- 直接调用 ➔ [`ctc_loss_impl`](#2-ctc_loss_impl-template)
- 扩展说明:
  - 优点: 避免 Tensor→IntArray 转换开销，性能更优，适合 lengths 在 CPU 上的场景
  - 功能: 直接将 IntArrayRef 传递给 `ctc_loss_impl` 模板，并保留 reduction 与 zero_infinity 逻辑
  - 场景: 作为快速路径，对长度已知且无需再计算的情况最优

---

## 4. Dispatcher Registered Ops

- **`at::_ctc_loss`** ➔ CPU native 前向内核<br>  ➔ [`ctc_loss_cpu`](#5-ctc_loss_cpu)
- **`at::_cudnn_ctc_loss`** ➔ cuDNN 前向内核 (返回 loss + alpha)
- **`at::_ctc_loss_backward`** ➔ CPU native 后向内核<br>  ➔ [`ctc_loss_backward_cpu`](#6-ctc_loss_backward_cpu)

---

## 5. CPU Native 前向：`ctc_loss_cpu`

### Signature
```cpp
std::tuple<Tensor, Tensor>
ctc_loss_cpu(
    const Tensor& log_probs,
    const Tensor& targets,
    IntArrayRef input_lengths,
    IntArrayRef target_lengths,
    int64_t BLANK,
    bool zero_infinity
);
```

- Dispatcher 在 CPU 上的具体实现。
- 内部使用 `AT_DISPATCH_FLOATING_TYPES` ➔ [前向模板](#7-ctc_loss_cpu_template)
- 功能与处理:
  - 输入支持 2D/3D 张量 ([T,C] 或 [B,T,C])
  - 根据 input_lengths 和 target_lengths 计算每条序列的实际长度
  - 调用 `get_clamped_target_length` 确保 target 长度合法
  - 分配输出张量 `(neg_log_likelihood, log_alpha)`，保持与输入同 dtype
  - 通过 `AT_DISPATCH_FLOATING_TYPES` 调用前向模板，支持多种浮点类型

---

## 6. CPU Native 后向：`ctc_loss_backward_cpu`

### Signature
```cpp
Tensor ctc_loss_backward_cpu(
    const Tensor& grad,
    const Tensor& log_probs,
    const Tensor& targets,
    IntArrayRef input_lengths,
    IntArrayRef target_lengths,
    const Tensor& neg_log_likelihood,
    const Tensor& log_alpha,
    int64_t BLANK,
    bool zero_infinity
);
```

- Dispatcher 在 CPU 上的反向实现。
- 内部使用 `AT_DISPATCH_FLOATING_TYPES` ➔ [后向模板](#8-ctc_loss_backward_cpu_template)
- 功能与处理:
  - 接收上游梯度和前向输出 `(neg_log_likelihood, log_alpha)`
  - 初始化后向 β 递推，从序列末端开始计算
  - 结合 α·β 计算损失对 log_probs 的梯度
  - 通过 `AT_DISPATCH_FLOATING_TYPES` 支持多种数据类型
  - 如启用 zero_infinity，将 inf 梯度置零，避免数值异常

---

## 7. 前向模板：`ctc_loss_cpu_template`

```cpp
template<typename scalar_t, ScalarType target_scalar_type>
std::tuple<Tensor, Tensor> ctc_loss_cpu_template(
    const Tensor& log_probs,
    const Tensor& targets,
    IntArrayRef input_lengths,
    IntArrayRef target_lengths,
    int64_t BLANK
);
```

- 实现 CTC 前向 DP + log-sum-exp，生成 `(neg_log_likelihood, log_alpha)`。
- 特点与处理:
  - 使用 log-sum-exp 提高数值稳定性
  - 模板参数支持多种浮点与目标类型
  - 通过动态规划计算 neg_log_likelihood 和 log_alpha
  - 处理连续相同 target 与 blank 位置特殊转移
  - 使用 clamp 保护索引，避免越界

---

## 8. 后向模板：`ctc_loss_backward_cpu_template`

```cpp
template<typename scalar_t, ScalarType target_scalar_type>
Tensor ctc_loss_backward_cpu_template(
    const Tensor& grad_out,
    const Tensor& log_probs,
    const Tensor& targets,
    IntArrayRef input_lengths,
    IntArrayRef target_lengths,
    const Tensor& neg_log_likelihood,
    const Tensor& log_alpha,
    int64_t BLANK,
    bool zero_infinity
);
```

- 实现 CTC 后向β递推 + α·β累加 + eq.(16) 梯度封装。
- 特点与处理:
  - 初始化 β，并结合 α 计算元素级梯度
  - 实现公式 eq.(16)，按照论文推导顺序
  - 支持 zero_infinity，将无穷梯度置零
  - 兼顾空序列与全 blank 情形的边界处理

---

## cuDNN CTC Loss

- 由 `at::_cudnn_ctc_loss` 调用 cuDNN 库。
- 后向梯度通过 `derivatives.yaml` 注册。

---

> **跳转说明**：
> 点击[章节标题](#对应章节锚点)可快速跳转。

---
