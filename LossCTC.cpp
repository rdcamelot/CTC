// 版权所有 (c) 2018 MathInf GmbH, Thomas Viehmann
// 使用 BSD-3-Clause 许可证授权
// 本文件实现了连接时序分类（CTC）损失的 CPU 端版本。
// 主要参考 Graves 等人在 ICML 2006 论文中提出的算法，该论文使用 1-based 索引，此处改为 0-based 索引以符合 C++ 常规。
// Graves 论文中将概率表示为 y；在此代码中，我们使用 log_probs（对数概率）来表示输入。
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS // 限制操作符仅能通过方法调用，以提升类型安全

#include <ATen/core/Tensor.h>            // 定义 Tensor 类，PyTorch 的多维数组数据结构
#include <ATen/Dispatch.h>               // 提供按张量标量类型分派实现的宏
#include <ATen/Parallel.h>               // 并行计算工具，如 parallel_for
#include <ATen/TensorIterator.h>         // 张量迭代器，方便按元素遍历和操作
#include <ATen/TensorOperators.h>        // 张量算子重载，支持数学运算符
#include <ATen/native/Fill.h>            // 本地 fill 内核，用于给张量填充值
#include <c10/util/irange.h>             // 整数范围迭代工具，用于简化循环逻辑
#include <ATen/TensorSubclassLikeUtils.h> // 张量子类辅助工具，支持子类化张量操作

// 选择包含方式：
// 如果未定义 AT_PER_OPERATOR_HEADERS，则使用聚合头文件，包含所有算子声明；
// 否则按需包含具体算子头，以减少编译开销
#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>       // 通用算子函数声明，包含所有 ATen 操作
#include <ATen/NativeFunctions.h> // 本地(native)算子实现声明
#else
#include <ATen/ops/_ctc_loss.h>                 // ctc_loss 操作接口
#include <ATen/ops/_ctc_loss_backward.h>        // ctc_loss 后向操作接口
#include <ATen/ops/_ctc_loss_backward_native.h> // 本地(native)后向实现接口
#include <ATen/ops/_ctc_loss_native.h>          // 本地(native)前向实现接口
#include <ATen/ops/_cudnn_ctc_loss.h>           // cuDNN ctc_loss 操作接口
#include <ATen/ops/_use_cudnn_ctc_loss.h>       // 判断是否使用 cuDNN ctc_loss 接口
#include <ATen/ops/ctc_loss_native.h>           // ctc_loss 本地(native)操作接口
#include <ATen/ops/empty.h>                     // empty 操作接口
#include <ATen/ops/empty_like.h>                // empty_like 操作接口
#include <ATen/ops/full_like.h>                 // full_like 操作接口
#include <ATen/ops/tensor.h>                    // tensor 张量创建操作接口
#include <ATen/ops/where.h>                     // where 条件选择操作接口
#include <ATen/ops/zeros.h>                     // zeros 创建全零张量操作接口
#endif

#include <type_traits>
// C++ 标准库头，提供类型特性检查等编译期工具，如 std::enable_if, std::is_same
#include <utility>

// at::native 命名空间: 包含 PyTorch 原生实现细节
namespace at::native {

// 匿名命名空间: 内部链接，仅在本文件作用域可见，避免符号冲突
namespace {

// 此“临时”函数将原始标签序列转换为带空白(BLANK)的扩展序列
// 扩展后序列长度为 2*L+1，在真实标签间插入空白，以便在 CTC 前向-后向算法中统一处理
// 注意：未进行边界检查，调用时需确保 idx 在合法范围内，否则行为未定义
template<typename target_t>
static inline int64_t get_target_prime(target_t* target, int64_t offset, int64_t stride, int64_t idx, int64_t BLANK) {
  if (idx % 2 == 0) {
    return BLANK;
  } else {
    return target[offset + stride * (idx / 2)];
  }
}

// ctc_loss_allocate_outputs: 分配并初始化前向算法所需的输出张量
// 参数:
//   log_probs: 张量形状为 (input_len, batch_size, num_labels)，存储每个时间步每个标签的对数概率
//   targets: 一维或二维标签张量，存储原始目标序列 (int64)
//   input_lengths: 长度为 batch_size 的数组，表示每个序列实际长度
//   target_lengths: 长度为 batch_size 的数组，表示每个目标序列长度
//   BLANK: 空白标签索引，用于 CTC 算法中插入分隔符
// 返回:
//   neg_log_likelihood: (batch_size) 张量，用于存放最终的负对数似然
//   log_alpha: (batch_size, input_len, 2*max_target_length+1) 张量，用于存放前向概率 alpha
//   tg_target_stride: 序列在 targets 张量中跨步大小，用于读取目标标签
//   tg_batch_offsets: 长度为 batch_size 的向量，存放每个批次在 targets 中的起始偏移
template<typename scalar_t, ScalarType target_scalar_type>
std::tuple<Tensor, Tensor, size_t, std::vector<int64_t>> ctc_loss_allocate_outputs(const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths, int64_t BLANK) {
  // log_probs: input_len x batch_size x num_labels
  // targets [int64]: batch_size x target_length OR sum(target_lengths)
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

// 此核函数实现了前向-后向算法（第4.1节）中 alpha 计算的核心逻辑。
// 一个小变体是使用对数计算以提高数值稳定性（log_probs 和 log_alpha 都是在对数空间中存储）。
// 该函数返回损失（负对数似然）和所有时刻的 alpha 值，其中 alpha 张量用于后向传播步骤。
// 用户层面的 ctc_loss 函数会隐藏 alpha，仅返回最终损失值。
// 说明：此部分负责在对数空间中累积每个时间步和扩展标签状态的概率，并在末尾根据可能的路径合并计算最终损失，用于CTC训练。
template<typename scalar_t, ScalarType target_scalar_type>
std::tuple<Tensor, Tensor> ctc_loss_cpu_template(const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths, int64_t BLANK) {
  TORCH_CHECK(log_probs.numel() > 0, "log_probs tensor must not be empty"); // 确保输入非空

  // log_probs: input_len x batch_size x num_labels (T x B x C)
  // targets [int64]: batch_size x target_length OR sum(target_lengths)
  constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity(); // 负无穷，用于 log-space 下溢保护
  using target_t = typename std::conditional_t<target_scalar_type == kInt, int, int64_t>; // 根据 targets 标量类型选择整数类型

  Tensor neg_log_likelihood, log_alpha; // 输出: 负对数似然和前向概率张量
  size_t tg_target_stride; // targets 在内存中的跨步，用于索引
  std::vector<int64_t> tg_batch_offsets; // 每个 batch 在 targets 中的起始偏移

  // 分配输出张量及索引数据
  if (targets.scalar_type() == kLong) {
    std::tie(neg_log_likelihood, log_alpha,tg_target_stride, tg_batch_offsets) =
        ctc_loss_allocate_outputs<scalar_t, kLong>(
            log_probs, targets, input_lengths, target_lengths, BLANK);
  } else {
    std::tie(neg_log_likelihood, log_alpha, tg_target_stride, tg_batch_offsets) =
        ctc_loss_allocate_outputs<scalar_t, kInt>(
            log_probs, targets, input_lengths, target_lengths, BLANK);
  }

  int64_t batch_size = log_probs.size(1); // 批大小 B

  auto lpp  = log_probs.permute({1,0,2}); // 转为 (B, T, C)
  auto log_probs_a_global = lpp.accessor<const scalar_t, 3>(); // 创建高效访问器
  auto log_alpha_a_global = log_alpha.accessor<scalar_t, 3>(); // 同上，用于写入
  auto targets_data = targets.const_data_ptr<target_t>(); // 原始标签指针，供 get_target_prime 访问
  auto neg_log_likelihood_a = neg_log_likelihood.accessor<scalar_t, 1>(); // 输出负对数似然访问器

  // 初始化 t=0 时刻的 alpha 值为 -inf
  log_alpha.narrow(1, 0, 1).fill_(neginf);

  // 并行遍历每个 batch
  at::parallel_for(0, batch_size, 0, [&](int64_t start, int64_t end) {
    for (const auto b : c10::irange(start, end)) {
      int64_t input_length = input_lengths[b]; // 当前序列时间长度 T_b
      int64_t target_length = target_lengths[b]; // 当前序列目标长度 L_b
      auto log_probs_a = log_probs_a_global[b];
      auto log_alpha_a = log_alpha_a_global[b];
      int64_t tg_batch_offset = tg_batch_offsets[b];

      if (input_length == 0) {
        // 若时间长度为0，损失为是否无目标序列的特殊处理
        scalar_t log_likelihood = target_length == 0 ? 0 : neginf;
        neg_log_likelihood_a[b] = -log_likelihood;
        continue;
      }

      // t=0, s=0: 初始空白状态
      log_alpha_a[0][0] = log_probs_a[0][BLANK];
      // t=0, s=1: 第一个真实标签状态
      if (target_length > 0)
        log_alpha_a[0][1] = log_probs_a[0][get_target_prime(targets_data, tg_batch_offset, tg_target_stride, 1, BLANK)];

      // 对 t=1..T_b-1 递推计算 alpha
      for (const auto t : c10::irange(1, input_length)) {
        for (const auto s : c10::irange(2*target_length+1)) {
          // 计算扩展标签索引 s 对应的 target'
          auto current_target_prime = get_target_prime(targets_data, tg_batch_offset, tg_target_stride, s, BLANK);

          // la1, la2, la3 对应 eq (6) 三个前向来源
          scalar_t la1 = log_alpha_a[t-1][s]; // 不移动
          scalar_t lamax = la1; // 用于 log-sum-exp 的最大值
          scalar_t la2, la3;
          if (s > 0) {
            // la2: 左移一位 (match或blank间隔)
            la2 = log_alpha_a[t-1][s-1];
            if (la2 > lamax)
              lamax = la2;
          } else {
            la2 = neginf;
          }
          if ((s > 1) && (get_target_prime(targets_data, tg_batch_offset, tg_target_stride, s-2, BLANK) !=
                          current_target_prime)) {
            // la3: 跨过同类标签，避免重复
            la3 = log_alpha_a[t-1][s-2];
            if (la3 > lamax)
              lamax = la3;
          } else {
            la3 = neginf;
          }
          if (lamax == neginf) // 若均为 -inf，则手动设为0以计算
            lamax = 0;
          // 使用 log-sum-exp 稳定计算并更新 alpha[t][s]
          log_alpha_a[t][s] = std::log(std::exp(la1-lamax)+std::exp(la2-lamax)+std::exp(la3-lamax))+lamax + log_probs_a[t][current_target_prime];
        }
      }
      // 根据 eq (8)，末尾两个路径累加并取负得到损失
      if (target_length == 0) {
        // if the target is empty then there is no preceding BLANK state and hence there is no path to merge
        neg_log_likelihood_a[b] = -log_alpha_a[input_length-1][0];
      } else {
        scalar_t l1 = log_alpha_a[input_length-1][target_length*2];
        scalar_t l2 = log_alpha_a[input_length-1][target_length*2-1];
        scalar_t m = std::max(l1, l2);
        m = ((m == neginf) ? 0 : m);
        scalar_t log_likelihood = std::log(std::exp(l1-m)+std::exp(l2-m))+m;
        neg_log_likelihood_a[b] = -log_likelihood;
      }
    }
  });

  return std::make_tuple(neg_log_likelihood, log_alpha);
}

// This is the backward. It consists of two phases:
// a) computing the beta analogous to the alphas in the forward (backward half of the forward-backward algorithm) (eq (10) and (11))
// b) collecting the per-activation characters for all s and wrapping the gradient (eq (16), the collection is the sum)
// 此函数实现 CTC 后向计算，分两步：
// a）计算与前向 α 相对应的 β（前向-后向算法的后向阶段），参见公式 (10) 和 (11)
// b）对所有扩展标签 s 的 α·β 进行累加，从而构建梯度，参见公式 (16)
template<typename scalar_t, ScalarType target_scalar_type>
Tensor ctc_loss_backward_cpu_template(const Tensor& grad_out, const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths,
                                      const Tensor& neg_log_likelihood, const Tensor& log_alpha, int64_t BLANK, bool zero_infinity) {
  // 定义负无穷，用于 log 空间下的溢出保护
  constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity(); // 对数空间中的 0
  // 根据模板参数选择目标标签类型：kInt 对应 int，否则 int64_t
  using target_t = typename std::conditional_t<target_scalar_type == kInt, int, int64_t>;
  // 获取最大输入时间步 T
  int64_t max_input_length = log_probs.size(0);
  // 获取批次大小 B
  int64_t batch_size = log_probs.size(1);
  // 获取标签类别数 C
  int64_t num_labels = log_probs.size(2);
  // 初始化梯度张量 grad，为 log(0)（-inf），后续累加 alpha*beta
  Tensor grad = at::full_like(log_probs, neginf, LEGACY_CONTIGUOUS_MEMORY_FORMAT);

  // 以下为目标序列索引的辅助变量初始化
  int64_t tg_target_stride = 0;             // 单条序列的跨步
  int64_t max_target_length = 0;            // 所有序列的最大长度
  std::vector<int64_t> tg_batch_offsets(batch_size); // 每个批次起始偏移

  // 处理 targets 张量的一维/二维两种存储格式
  if (targets.dim() == 1) { // 一维拼接形式
    int64_t pos = 0;
    for (const auto i : c10::irange(batch_size)) {
      tg_batch_offsets[i] = pos;                            // 存储当前批次偏移
      pos += target_lengths[i];                              // 更新偏移
      max_target_length = std::max(max_target_length, target_lengths[i]); // 更新最大长度
    }
    tg_target_stride = targets.stride(0);                   // 一维情况下的跨步
  } else { // 二维形式 [B x L]
    int64_t tg_batch_stride = targets.stride(0);            // 行跨步
    for (const auto i : c10::irange(batch_size)) {
      tg_batch_offsets[i] = i * tg_batch_stride;            // 计算每行偏移
    }
    tg_target_stride = targets.stride(1);                   // 列跨步
    max_target_length = targets.size(1);                    // 最大标签长度
  }

  // 分配后向概率 β 张量，形状同 log_alpha
  Tensor log_beta = at::empty_like(log_alpha, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  // 将 log_probs 从 (T, B, C) 重排到 (B, T, C) 方便按批次访问
  auto lpp = log_probs.permute({1,0,2});
  auto log_probs_a_global = lpp.accessor<const scalar_t,3>();  // log_probs 访问器
  auto log_alpha_a_global = log_alpha.accessor<const scalar_t,3>(); // 前向概率访问器
  auto log_beta_a_global = log_beta.accessor<scalar_t,3>();   // 后向概率访问器
  // 将 grad 重排以便写入
  auto gp = grad.permute({1,0,2});
  auto grad_a_global = gp.accessor<scalar_t,3>();            // 梯度访问器
  auto targets_data = targets.const_data_ptr<target_t>();    // 原始目标指针
  auto grad_out_a = grad_out.accessor<const scalar_t,1>();   // 上游梯度访问器

  // 构造用于填充值的迭代器，用于不同维度的 fill 操作
  auto create_fill_iterator = [](const Tensor& tensor, IntArrayRef squash_dims) {
    return TensorIteratorConfig()
      .set_check_mem_overlap(false)  // Fill 操作允许重叠
      .check_all_same_dtype(false)
      .add_output(tensor)
      .resize_outputs(false)
      .declare_static_shape(tensor.sizes(), squash_dims)
      .build();
  };
  const auto fill_iter = create_fill_iterator(grad, {1});            // 用于 grad 整体清零
  const auto fill_1d_iter = create_fill_iterator(grad, {0,1});      // 用于清除多余 t 步的 grad
  const auto fill_log_beta_1d_iter = create_fill_iterator(log_beta, {0,1}); // 用于清除多余 t 步的 β

  // 并行遍历每个批次，计算 β 和累积梯度
  at::parallel_for(0, batch_size, 0, [&](int64_t start, int64_t end) {
    TensorIterator fill_iter_local(fill_iter);
    TensorIterator fill_1d_iter_local(fill_1d_iter);
    TensorIterator fill_log_beta_1d_iter_local(fill_log_beta_1d_iter);

    for (const auto b : c10::irange(start, end)) {
      // 读取当前批次的负对数似然 nll
      scalar_t nll = neg_log_likelihood.accessor<scalar_t,1>()[b];
      auto grad_a = grad_a_global[b];                         // 当前批次的 grad 视图
      // 若开启 zero_infinity 且 nll 为 inf，则直接清零 grad
      if (zero_infinity && nll == std::numeric_limits<scalar_t>::infinity()) {
        fill_iter_local.unsafe_replace_operand(0, grad_a.data());
        fill_stub(kCPU, fill_iter_local, 0);
        continue;
      }

      // 获取当前批次的各类访问器
      auto log_probs_a = log_probs_a_global[b];
      auto log_alpha_a = log_alpha_a_global[b];
      auto log_beta_a = log_beta_a_global[b];
      int64_t input_length = input_lengths[b];                 // 当前序列实际长度 T_b
      int64_t target_length = target_lengths[b];               // 当前目标长度 L_b
      int64_t tg_batch_offset = tg_batch_offsets[b];           // 当前目标偏移

      // 阶段1：初始化 β 的最后一步（t = T_b-1）
      if (input_length > 0) {
        // 清空 log_beta 在 t=T_b-1 那一行
        fill_log_beta_1d_iter_local.unsafe_replace_operand(0, log_beta_a[input_length-1].data());
        fill_stub(kCPU, fill_log_beta_1d_iter_local, neginf);
        // β[T_b-1][s=2L] = log_probs[T_b-1][BLANK]
        log_beta_a[input_length-1][2*target_length] = log_probs_a[input_length-1][BLANK];
        // grad[T_b-1][BLANK] 累加 α·β
        grad_a[input_length-1][BLANK] = log_alpha_a[input_length-1][2*target_length] + log_beta_a[input_length-1][2*target_length];
        if (target_length > 0) {
          // 同理处理 s=2L-1
          auto cur = get_target_prime(targets_data, tg_batch_offset, tg_target_stride, 2*target_length-1, BLANK);
          log_beta_a[input_length-1][2*target_length-1] = log_probs_a[input_length-1][cur];
          grad_a[input_length-1][cur] = log_alpha_a[input_length-1][2*target_length-1] + log_beta_a[input_length-1][2*target_length-1];
        }
      }

      // 阶段2：递推计算 β[t][s] 并累积 α[t][s]·β[t][s]
      for (int64_t t = input_length-2; t >= 0; --t) {
        for (int64_t s = 2*target_length; s >= 0; --s) {
          // 读取后续时间步的 β 值
          scalar_t lb1 = log_beta_a[t+1][s]; scalar_t lbmax = lb1;
          scalar_t lb2, lb3;
          auto cur = get_target_prime(targets_data, tg_batch_offset, tg_target_stride, s, BLANK);
          // 来源1: stay
          // 来源2: move from s+1
          if (s < 2*target_length) {
            lb2 = log_beta_a[t+1][s+1]; if (lb2 > lbmax) lbmax = lb2;
          } else lb2 = neginf;
          // 来源3: skip duplicate
          if (s < 2*target_length-1 && get_target_prime(targets_data, tg_batch_offset, tg_target_stride, s+2, BLANK) != cur) {
            lb3 = log_beta_a[t+1][s+2]; if (lb3 > lbmax) lbmax = lb3;
          } else lb3 = neginf;
          if (lbmax == neginf) lbmax = 0;
          // log-sum-exp 计算 β
          log_beta_a[t][s] = std::log(std::exp(lb1-lbmax)+std::exp(lb2-lbmax)+std::exp(lb3-lbmax)) + lbmax + log_probs_a[t][cur];
          // 累积 α·β
          scalar_t lab = log_alpha_a[t][s] + log_beta_a[t][s];
          scalar_t &dst = grad_a[t][cur];
          if (dst == neginf) dst = lab;
          else {
            auto m2 = std::max(dst, lab);
            dst = std::log(std::exp(dst-m2)+std::exp(lab-m2)) + m2;
          }
        }
      }

      // 阶段3：根据公式 (16) 包装最终梯度值
      scalar_t gr = grad_out_a[b];
      for (const auto t : c10::irange(input_length)) {
        for (const auto c : c10::irange(num_labels)) {
          scalar_t &r = grad_a[t][c]; scalar_t lp = log_probs_a[t][c];
          // ∂L/∂log_prob = e^{lp} - e^{lab + nll - lp}
          r = (std::exp(lp) - std::exp(r + nll - lp)) * gr;
        }
      }

      // 清除多余时间步的梯度
      for (auto l : c10::irange(input_length, max_input_length)) {
        fill_1d_iter_local.unsafe_replace_operand(0, grad_a[l].data());
        fill_stub(kCPU, fill_1d_iter_local, 0);
      }
    }
  });

  return grad;
}

} // namespace

// 元信息函数 (meta): 仅分配并返回负对数似然和前向概率张量 log_alpha，不执行前向算法计算。
// 放置于 at::native 命名空间中但匿名内部命名空间之外，以便 PyTorch 调度器可以访问此接口。
std::tuple<Tensor, Tensor> ctc_loss_meta(const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths, int64_t BLANK, bool zero_infinity) {
  // 忽略 zero_infinity 参数，仅在后向计算时使用，此处无需处理
  (void)zero_infinity; // only used for backwards
  // 根据 log_probs 的浮点类型分发表达式，生成对应模板实例
  return AT_DISPATCH_FLOATING_TYPES(
      log_probs.scalar_type(), "ctc_loss_meta", [&] {
        // 声明输出张量变量，用于存放分配的 neg_log_likelihood 和 log_alpha
        Tensor neg_log_likelihood, log_alpha;
        // 根据 targets 张量的标量类型调用不同模板，分配输出张量和相关偏移信息
        if (targets.scalar_type() == kLong) {
          std::tie(neg_log_likelihood, log_alpha, std::ignore, std::ignore) =
              ctc_loss_allocate_outputs<scalar_t, kLong>(log_probs, targets, input_lengths, target_lengths, BLANK);
        } else {
          std::tie(neg_log_likelihood, log_alpha, std::ignore, std::ignore) =
              ctc_loss_allocate_outputs<scalar_t, kInt>(log_probs, targets, input_lengths, target_lengths, BLANK);
        }
        // 返回已分配的负对数似然和前向概率张量
        return std::make_tuple(neg_log_likelihood, log_alpha);
      });
}

// CPU 前向接口：调用 ctc_loss_cpu_template 完成前向 Loss 计算
std::tuple<Tensor, Tensor> ctc_loss_cpu(const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths, int64_t BLANK, bool zero_infinity) {
  // 忽略 zero_infinity 参数，仅在后向使用
  (void)zero_infinity;
  // 根据 log_probs 的浮点类型分发表达式，调用对应模板实例
  return AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_cpu", [&] {
      // 根据 targets 张量的标量类型选择模板参数，并调用前向实现
      if (targets.scalar_type() == kLong) {
        return ctc_loss_cpu_template<scalar_t, kLong>(log_probs, targets, input_lengths, target_lengths, BLANK);
      } else {
        return ctc_loss_cpu_template<scalar_t, kInt>(log_probs, targets, input_lengths, target_lengths, BLANK);
      }
  });
}


// 接受 Tensor 版本的接口: 将 input_lengths 和 target_lengths 转为 IntArrayRef 后调用内部 _ctc_loss
std::tuple<Tensor, Tensor> ctc_loss_tensor(const Tensor& log_probs, const Tensor& targets, const Tensor& input_lengths, const Tensor& target_lengths, int64_t BLANK, bool zero_infinity) {
  // 检查 input_lengths 和 target_lengths 是否为整数类型
  TORCH_CHECK(isIntegralType(input_lengths.scalar_type(), /*includeBool=*/false), "input_lengths must be integral");
  TORCH_CHECK(isIntegralType(target_lengths.scalar_type(), /*includeBool=*/false), "target_lengths must be integral");

  // 将长度张量移动到 CPU 并转换为 int64，保证数据连续
  Tensor ilc = input_lengths.to(Device(at::kCPU), at::kLong).contiguous();
  Tensor tlc = target_lengths.to(Device(at::kCPU), at::kLong).contiguous();
  // 构造 IntArrayRef 供内部 API 使用
  IntArrayRef il(ilc.const_data_ptr<int64_t>(), ilc.numel());
  IntArrayRef tl(tlc.const_data_ptr<int64_t>(), tlc.numel());

  // 调用内部本地实现 _ctc_loss 并返回 loss 和 log_alpha
  return at::_ctc_loss(log_probs, targets, il, tl, BLANK, zero_infinity);
}

// CPU 后向接口：按照 log_probs 的浮点类型和 targets 的整型类型，调用相应的后向计算模板，计算梯度
Tensor ctc_loss_backward_cpu(const Tensor& grad, const Tensor& log_probs, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths,
                             const Tensor& neg_log_likelihood, const Tensor& log_alpha, int64_t BLANK, bool zero_infinity) {
  return AT_DISPATCH_FLOATING_TYPES(log_probs.scalar_type(), "ctc_loss_backward_cpu", [&] {
      // 根据 targets 张量的标量类型分派不同的模板实例
      if (targets.scalar_type() == kLong) {
        // targets 为 int64 时，调用 kLong 版本模板
        return ctc_loss_backward_cpu_template<scalar_t,kLong>(grad, log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, BLANK, zero_infinity);
      } else {
        // targets 为 int32 时，调用 kInt 版本模板
        return ctc_loss_backward_cpu_template<scalar_t,kInt>(grad, log_probs, targets, input_lengths, target_lengths, neg_log_likelihood, log_alpha, BLANK, zero_infinity);
      }
  });
}

// 接受 Tensor 版本的后向接口：
// - 检查输入长度张量的类型是否合法（必须为整数类型）
// - 将 input_lengths 和 target_lengths 转移至 CPU 并转换为 int64 连续张量
// - 构造 IntArrayRef 以供本地实现使用
// - 调用 at::_ctc_loss_backward 执行实际的后向梯度计算
Tensor ctc_loss_backward_tensor(
    const Tensor& grad,
    const Tensor& log_probs,
    const Tensor& targets,
    const Tensor& input_lengths,
    const Tensor& target_lengths,
    const Tensor& neg_log_likelihood,
    const Tensor& log_alpha,
    int64_t BLANK,
    bool zero_infinity) {
  TORCH_CHECK(
      isIntegralType(input_lengths.scalar_type(), /*includeBool=*/false),
      "input_lengths must be integral"); // 确保 input_lengths 张量元素为整数类型
  TORCH_CHECK(isIntegralType(target_lengths.scalar_type(), /*includeBool=*/false), "target_lengths must be integral"); // 确保 target_lengths 张量元素为整数类型

  Tensor ilc = input_lengths.to(Device(at::kCPU), at::kLong).contiguous(); // 将 input_lengths 转为 CPU 上的 int64 连续张量
  Tensor tlc = target_lengths.to(Device(at::kCPU), at::kLong).contiguous(); // 将 target_lengths 转为 CPU 上的 int64 连续张量
  IntArrayRef il(ilc.data_ptr<int64_t>(), ilc.numel()); // 构造指向 input_lengths 数据的 IntArrayRef
  IntArrayRef tl(tlc.data_ptr<int64_t>(), tlc.numel()); // 构造指向 target_lengths 数据的 IntArrayRef
  return at::_ctc_loss_backward(grad, log_probs, targets, il, tl, neg_log_likelihood, log_alpha, BLANK, zero_infinity); // 调用本地后向算子计算梯度
}

namespace {

// 匿名命名空间：内部工具函数，仅在本文件可见，避免符号冲突并利于优化
// 将长度列表转换为 Tensor 并进行最小值截断，保证所有长度至少为 1，防止后续除以零等错误
Tensor get_clamped_target_length(
    IntArrayRef target_lengths,
    const TensorOptions& options) {
  // 根据输入的 IntArrayRef 构造新张量，并用 clamp_min(1) 将所有小于1的值设为1
  return at::tensor(target_lengths, options).clamp_min(1);
}

// 重载版本：接受 Tensor 类型的 target_lengths
Tensor get_clamped_target_length(
    const Tensor & target_lengths,
    const TensorOptions& options) {
  // 对已有张量执行最小值截断
  return target_lengths.clamp_min(1);
}
} // namespace

// this wrapper function dispatches to the native and cudnn implementations and hides the alpha/grad from the user (by just returning the loss)
// the gradient is implemented for _cudnn_ctc_loss (just in derivatives.yaml) and _ctc_loss and this function has automatic gradients
// it also handles the reduction if desired
// 内部 Wrapper 函数：根据设备和参数调度到 cuDNN 或本地实现，并处理归约
template <typename LengthsType>
Tensor ctc_loss_impl(const Tensor& log_probs_, const Tensor& targets, LengthsType input_lengths, LengthsType target_lengths, int64_t BLANK, int64_t reduction, bool zero_infinity) {
    // 判断是否带有 batch 维度：dim==3 表示 (B, T, C)，否则为单序列 (T, C)
    auto is_batched = log_probs_.dim() == 3;
    // 如果没有 batch 维，则在第1维插入一个(大小为1)的 batch 维，方便统一处理
    Tensor log_probs = is_batched ? log_probs_ : log_probs_.unsqueeze(1);
    // 判断是否可使用 cuDNN 实现：需在 CUDA 设备上且满足 at::_use_cudnn_ctc_loss 的条件
    bool use_cudnn =
        (log_probs.device().type() == at::kCUDA) &&
        at::_use_cudnn_ctc_loss(log_probs, targets, input_lengths, target_lengths, BLANK);

    // 声明结果张量，用于存放每个样本的 CTC 损失值
    Tensor res;
    if (use_cudnn) {
        // 使用 cuDNN 原生实现计算 CTC Loss，并获取返回 tuple 的第一个元素
        res = std::get<0>(at::_cudnn_ctc_loss(
            log_probs, targets, input_lengths, target_lengths, BLANK,
            /*deterministic=*/true, zero_infinity));
    } else {
        // 使用本地本地(native)实现计算 CTC Loss
        // 自动将 targets 转移到 log_probs 所在设备并转换为 int64
        res = std::get<0>(at::_ctc_loss(
            log_probs,
            targets.to(log_probs.device(), kLong),
            input_lengths,
            target_lengths,
            BLANK,
            zero_infinity));
        if (zero_infinity) {
            // 如果启用 zero_infinity，将无穷大损失替换为 0，避免后续计算出现 NaN
            res = at::where(
                res == Scalar(std::numeric_limits<double>::infinity()),
                at::zeros({}, res.options()),
                res);
        }
    }
    if (reduction == at::Reduction::Mean) {
        // Mean 模式：先按每个样本的目标长度进行归一化，再对所有样本求平均
        auto target_lengths_t = get_clamped_target_length(target_lengths, res.options());
        return (res / target_lengths_t).mean();
    } else if (reduction == at::Reduction::Sum) {
        // Sum 模式：对所有样本的 loss 值求和
        return res.sum();
    }
    // 无归约模式：若原本为单条序列，需去除临时插入的 batch 维
    return is_batched ? std::move(res) : res.squeeze(0);
} 

// 确保 花括号正确，使得函数在 at::native 命名空间中，否则会报错无法找到定义

// Public CTC Loss 接口函数（CPU）
// 参数:
//   log_probs_: 输入的对数概率张量，形状为 (T, C) 或 (B, T, C)
//   targets: 目标标签序列张量
//   input_lengths: 每个序列的实际输入长度
//   target_lengths: 每个序列的目标长度
//   BLANK: 空白标签索引
//   reduction: 归约方式（None, Sum, Mean）
//   zero_infinity: 是否将无穷大损失归零
// 调用内部 ctc_loss_impl，隐藏中间 alpha/log 等结果，仅返回最终损失
Tensor ctc_loss(const Tensor& log_probs_, const Tensor& targets, IntArrayRef input_lengths, IntArrayRef target_lengths, int64_t BLANK, int64_t reduction, bool zero_infinity) {
  return ctc_loss_impl(log_probs_, targets, input_lengths, target_lengths, BLANK, reduction, zero_infinity);
}

// 便捷接口: 接受所有输入均为 Tensor 的 CTC Loss 版本
// 参数:
//   log_probs: 对数概率张量，形状 (T,C) 或 (B,T,C)
//   targets: 目标序列张量
//   input_lengths: 包含每个序列实际长度的张量
//   target_lengths: 包含每个序列目标长度的张量
//   BLANK: 空白标签索引
//   reduction: 归约方式 (None, Sum, Mean)
//   zero_infinity: 是否将无穷大损失置零
// 逻辑:
//   1. 当为 TensorSubclass 或可使用 cuDNN 时，直接调用通用模板 ctc_loss_impl;
//   2. 否则，检查并将长度张量转为 CPU int64 连续张量，构造 IntArrayRef;
//      调用 at::native::ctc_loss (接受 IntArrayRef 版本)
Tensor ctc_loss(const Tensor& log_probs, const Tensor& targets, const Tensor& input_lengths, const Tensor& target_lengths, int64_t BLANK, int64_t reduction, bool zero_infinity) {
    // 判断是否可使用 cuDNN 实现：需在 GPU 上且 at::_use_cudnn_ctc_loss 返回 true
    bool use_cudnn =
        (log_probs.device().type() == at::kCUDA) &&
        at::_use_cudnn_ctc_loss(
            log_probs, targets, input_lengths, target_lengths, BLANK);
    // 如果是 Tensor 子类（可能需要自定义 dispatch）或可使用 cuDNN，则调用通用模板 ctc_loss_impl
    if (at::areAnyTensorSubclassLike(
            {log_probs, targets, input_lengths, target_lengths}) || use_cudnn) {
        return ctc_loss_impl(log_probs, targets, input_lengths, target_lengths, BLANK, reduction, zero_infinity);
    }
    // 常规张量的快速路径：检查长度张量类型为整数
    TORCH_CHECK(isIntegralType(input_lengths.scalar_type(), /*includeBool=*/false), "input_lengths must be integral");
    TORCH_CHECK(isIntegralType(target_lengths.scalar_type(), /*includeBool=*/false), "target_lengths must be integral");

    // 将长度张量移动到 CPU 并转换为 int64 连续张量，准备构造 IntArrayRef
    at::Tensor ilc = input_lengths.to(Device(at::kCPU), at::kLong).contiguous();
    at::Tensor tlc = target_lengths.to(Device(at::kCPU), at::kLong).contiguous();
    // 构造 IntArrayRef，直接读取数据指针，不会触发额外 dispatch
    at::IntArrayRef il(ilc.const_data_ptr<int64_t>(), ilc.numel());
    at::IntArrayRef tl(tlc.const_data_ptr<int64_t>(), tlc.numel());
    // 调用内部接受 IntArrayRef 的 ctc_loss 实现，返回最终 loss 张量
    return at::native::ctc_loss(log_probs, targets, il, tl, BLANK, reduction, zero_infinity);
}

} // at::native
