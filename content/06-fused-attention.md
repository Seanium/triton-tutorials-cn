本教程提供由 Tri Dao 提出的 **FlashAttention-2** 算法（[FlashAttention-2 论文](https://tridao.me/publications/flash2/flash2.pdf)）的官方 Triton 实现，完整覆盖前向与反向传播、因果掩码（Causal Mask）分段调度、FP8（`float8_e5m2`）支持，以及面向 NVIDIA Hopper（SM90）与 Blackwell（SM100）架构的张量内存加速器（TMA，`TensorDescriptor`）与 Warp Specialization 优化。

> **致谢（Credits）**：OpenAI Kernel Team
>
> **扩展参考文献（Extra Credits）**：
> - 原始 FlashAttention 论文：[Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135)
> - 内存高效注意力在线归约算法：[Rabe & Staats, *Self-attention Does Not Need $O(n^2)$ Memory* (arXiv:2112.05682)](https://arxiv.org/pdf/2112.05682v2.pdf)

---

## 环境依赖与硬件架构检测

代码首先导入 `pytest`、`torch`、`triton` 与 `triton.tools.tensor_descriptor.TensorDescriptor`，并定义一组轻量级的运行时后端检测辅助函数，用于区分 CUDA 与 AMD HIP 后端，以及识别是否支持主机端 TMA 描述符（计算能力 $\ge 9$，即 Hopper SM90 及 Blackwell SM100）。

```python
"""
Fused Attention
===============

This is a Triton implementation of the Flash Attention v2 algorithm from Tri Dao (https://tridao.me/publications/flash2/flash2.pdf)

Credits: OpenAI kernel team

Extra Credits:

* Original flash attention paper (https://arxiv.org/abs/2205.14135)
* Rabe and Staats (https://arxiv.org/pdf/2112.05682v2.pdf)

"""

import pytest
import torch
import os

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_host_descriptor():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def is_blackwell():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 10


def is_hopper():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 9
```

---

## 前向传播内循环（`_attn_fwd_inner`）

`_attn_fwd_inner` 负责在固定的 $Q$ 块（`[BLOCK_M, HEAD_DIM]`，全程驻留于片上 SRAM/寄存器）上，沿序列维度遍历 $K$、$V$ 分块，并执行 FlashAttention-2 的在线安全 Softmax（Online Safe Softmax）与输出累加器更新。

该内循环包含以下关键设计要点：

1. **按 `STAGE` 划分遍历区间**：
   - `STAGE == 1`（因果掩码的**非对角带 off-band**）：处理 $[0,\ \text{start\_m} \cdot \text{BLOCK\_M})$，完全位于下三角区域，无需执行任何掩码判断；
   - `STAGE == 2`（因果掩码的**对角带 on-band**）：处理 $[\text{start\_m} \cdot \text{BLOCK\_M},\ (\text{start\_m}+1) \cdot \text{BLOCK\_M})$，需要应用下三角因果掩码 `offs_m[:, None] >= (start_n + offs_n[None, :])` 并将被遮蔽位置加上 `-1.0e6`；
   - 其他情况（`STAGE == 3`，即 `causal=False`）：无掩码地扫描全序列 $[0,\ N_{\text{CTX}})$。
2. **以 $2$ 为底的指数运算**：使用 `tl.math.exp2` 替代自然指数 `exp`（外层已将 `qk_scale` 预乘 $1/\ln 2 \approx 1.44269504$），直接映射到 GPU 硬件超越函数单元（SFU）的单周期近似指令 `EX2`。
3. **Blackwell Warp Specialization 累加器拆分**：当处于非 Hopper 架构且启用 `warp_specialize`、同时 `BLOCK_M == 128` 且 `HEAD_DIM == 128` 时，将 `acc` 沿 `HEAD_DIM` 拆分为 `acc0`、`acc1` 两半分别乘以重缩放因子 `alpha[:, None]` 再合并，以优化寄存器/张量内存流水线调度。
4. **FP8 转置 $V$ 加载**：当 `dtype == tl.float8e5` 时，通过 `desc_v.load([off_hz * HEAD_DIM, start_n]).T` 加载预转置存储的 $V$（Hopper 的 FP8 矩阵乘不支持非转置右操作数；代码注释指出非转置 FP8 $V$ 仅在 Blackwell 上受支持）。
5. **寄存器压力优化**：将 `l_i` 与 `m_i` 的更新放置在循环末尾，缩短活跃变量的生命周期，降低寄存器占用。

```python
@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q,  #
                    desc_k, desc_v,  #
                    off_hz, dtype: tl.constexpr, start_m, qk_scale,  #
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,  #
                    STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,  #
                    N_CTX: tl.constexpr, warp_specialize: tl.constexpr, IS_HOPPER: tl.constexpr):
    # range of values handled by this stage
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)
    # causal = False
    else:
        lo, hi = 0, N_CTX
    offset_y = off_hz * N_CTX
    offsetk_y = offset_y + lo
    offsetv_y = offset_y + lo
    # loop over k, v and update accumulator
    for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        k = desc_k.load([offsetk_y, 0]).T
        qk = tl.dot(q, k)
        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)
        # -- compute correction factor
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)
        # -- update output accumulator --
        if not IS_HOPPER and warp_specialize and BLOCK_M == 128 and HEAD_DIM == 128:
            BM: tl.constexpr = acc.shape[0]
            BN: tl.constexpr = acc.shape[1]
            acc0, acc1 = acc.reshape([BM, 2, BN // 2]).permute(0, 2, 1).split()
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc = tl.join(acc0, acc1).permute(0, 2, 1).reshape([BM, BN])
        else:
            acc = acc * alpha[:, None]
        # prepare p and v for the dot
        if dtype == tl.float8e5:
            v = desc_v.load([off_hz * HEAD_DIM, start_n]).T
        else:
            v = desc_v.load([offsetv_y, 0])
        p = p.to(dtype)
        # note that this non transposed v for FP8 is only supported on Blackwell
        acc = tl.dot(p, v, acc)
        # update m_i and l_i
        # place this at the end of the loop to reduce register pressure
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        offsetk_y += BLOCK_N
        offsetv_y += BLOCK_N
    return acc, l_i, m_i
```

---

## 主机端 TMA 描述符钩子与自动调优配置

当使用主机端 `TensorDescriptor`（TMA 描述符）配合 `@triton.autotune` 时，描述符必须在核函数启动前就知道当前候选配置选定的 `BLOCK_M` 与 `BLOCK_N`。为此，官方代码引入了以下配套机制：

- **`_host_descriptor_pre_hook`**：在每次 Autotune 配置执行前触发，将 `desc_q`、`desc_v`（按 `FP8_OUTPUT` 区分 `[HEAD_DIM, BLOCK_N]` 与 `[BLOCK_N, HEAD_DIM]`）、`desc_k` 与 `desc_o` 的 `block_shape` 原地更新为当前配置的分块尺寸；
- **`NUM_STAGES_OPTIONS` 与 `configs`**：在 AMD HIP 上固定 `num_stages = 1`，在 CUDA 上搜索 `[2, 3, 4]`；组合 `BLOCK_M ∈ {64, 128}`、`BLOCK_N ∈ {32, 64, 128}` 与 `num_warps ∈ {4, 8}`。在 `pytest` 环境下仅保留单组配置以确保测试可复现；
- **`keep(conf)`**：在 Hopper（SM90）上过滤掉 `BLOCK_M * BLOCK_N < 128 * 128` 且 `num_warps == 8` 的低效配置；
- **`prune_invalid_configs`**：在运行期提前剪枝，剔除 `BLOCK_M > N_CTX` 以及因果模式下（`STAGE != 1`）满足 `BLOCK_M < BLOCK_N` 的非法配置；
- **`_maybe_make_tensor_desc`**：统一兼容“主机端已传入 `tl.tensor_descriptor`”与“仅传入设备指针、需在核函数内调用 `tl.make_tensor_descriptor` 构造设备端描述符”两种路径。

```python
def _host_descriptor_pre_hook(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    HEAD_DIM = nargs["HEAD_DIM"]
    if not isinstance(nargs["desc_q"], TensorDescriptor):
        return
    nargs["desc_q"].block_shape = [BLOCK_M, HEAD_DIM]
    if nargs["FP8_OUTPUT"]:
        nargs["desc_v"].block_shape = [HEAD_DIM, BLOCK_N]
    else:
        nargs["desc_v"].block_shape = [BLOCK_N, HEAD_DIM]
    nargs["desc_k"].block_shape = [BLOCK_N, HEAD_DIM]
    nargs["desc_o"].block_shape = [BLOCK_M, HEAD_DIM]


if is_hip():
    NUM_STAGES_OPTIONS = [1]
elif supports_host_descriptor():
    NUM_STAGES_OPTIONS = [2, 3, 4]
else:
    NUM_STAGES_OPTIONS = [2, 3, 4]

configs = [
    triton.Config({'BLOCK_M': BM, 'BLOCK_N': BN}, num_stages=s, num_warps=w, pre_hook=_host_descriptor_pre_hook) \
    for BM in [64, 128]\
    for BN in [32, 64, 128]\
    for s in NUM_STAGES_OPTIONS \
    for w in [4, 8]\
]
if "PYTEST_VERSION" in os.environ:
    # Use a single config in testing for reproducibility
    configs = [
        triton.Config(dict(BLOCK_M=128, BLOCK_N=64), num_stages=2, num_warps=4, pre_hook=_host_descriptor_pre_hook),
    ]


def keep(conf):
    BLOCK_M = conf.kwargs["BLOCK_M"]
    BLOCK_N = conf.kwargs["BLOCK_N"]
    return not (is_cuda() and torch.cuda.get_device_capability()[0] == 9 and BLOCK_M * BLOCK_N < 128 * 128
                and conf.num_warps == 8)


def prune_invalid_configs(configs, named_args, **kwargs):
    N_CTX = kwargs["N_CTX"]
    STAGE = kwargs["STAGE"]

    # Filter out configs where BLOCK_M > N_CTX
    # Filter out configs where BLOCK_M < BLOCK_N when causal is True
    return [
        conf for conf in configs if conf.kwargs.get("BLOCK_M", 0) <= N_CTX and (
            conf.kwargs.get("BLOCK_M", 0) >= conf.kwargs.get("BLOCK_N", 0) or STAGE == 1)
    ]


@triton.jit
def _maybe_make_tensor_desc(desc_or_ptr, shape, strides, block_shape):
    if isinstance(desc_or_ptr, tl.tensor_descriptor):
        return desc_or_ptr
    else:
        return tl.make_tensor_descriptor(desc_or_ptr, shape, strides, block_shape)
```

---

## 前向传播主核函数（`_attn_fwd`）

`_attn_fwd` 按二维程序网格启动：

- `tl.program_id(0)` 对应查询序列维的分块索引 `start_m`；
- `tl.program_id(1)` 对应合并后的批次与注意力头索引 `off_hz`（拆分为 `off_z = off_hz // H` 与 `off_h = off_hz % H`）。

核函数将四维张量 $[Z, H, N_{\text{CTX}}, D]$ 视图化为二维张量 $[Z \cdot H \cdot N_{\text{CTX}},\ D]$（FP8 模式下 $V$ 视图化为 $[Z \cdot H \cdot D,\ N_{\text{CTX}}]$），一次性将当前 `q` 块加载至片上 SRAM，随后按位掩码规则调度两阶段内循环：

- 当 `causal=True` 时，外层传入 `STAGE = 3`（二进制 `11`）：
  1. `STAGE & 1` 成立，调用 `_attn_fwd_inner(..., STAGE=4 - 3 = 1)` 处理对角线左侧全部无掩码块；
  2. `STAGE & 2` 成立，调用 `_attn_fwd_inner(..., STAGE=2)` 处理对角线上的掩码块。
- 当 `causal=False` 时，外层传入 `STAGE = 1`（二进制 `01`）：
  1. `STAGE & 1` 成立，调用 `_attn_fwd_inner(..., STAGE=4 - 1 = 3)` 无掩码遍历完整 $[0, N_{\text{CTX}})$；
  2. `STAGE & 2` 不成立，直接跳过。

尾声阶段（Epilogue）计算以 $2$ 为底的对数归一化项 $M_i = m_i + \log_2(l_i)$ 并写回全局内存 `M`（供反向传播重计算 $P_{ij}$ 使用），同时执行最终归一化 `acc = acc / l_i[:, None]` 并将结果转为目标精度写入 `desc_o`。

```python
@triton.autotune(configs=list(filter(keep, configs)), key=["N_CTX", "HEAD_DIM", "FP8_OUTPUT", "warp_specialize"],
                 prune_configs_by={'early_config_prune': prune_invalid_configs})
@triton.jit
def _attn_fwd(sm_scale, M,  #
              Z, H, desc_q, desc_k, desc_v, desc_o, N_CTX,  #
              HEAD_DIM: tl.constexpr,  #
              BLOCK_M: tl.constexpr,  #
              BLOCK_N: tl.constexpr,  #
              FP8_OUTPUT: tl.constexpr,  #
              STAGE: tl.constexpr,  #
              warp_specialize: tl.constexpr,  #
              IS_HOPPER: tl.constexpr,  #
              ):
    dtype = tl.float8e5 if FP8_OUTPUT else tl.float16
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    y_dim = Z * H * N_CTX
    desc_q = _maybe_make_tensor_desc(desc_q, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1],
                                     block_shape=[BLOCK_M, HEAD_DIM])
    if FP8_OUTPUT:
        desc_v = _maybe_make_tensor_desc(desc_v, shape=[Z * H * HEAD_DIM, N_CTX], strides=[N_CTX, 1],
                                         block_shape=[HEAD_DIM, BLOCK_N])
    else:
        desc_v = _maybe_make_tensor_desc(desc_v, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1],
                                         block_shape=[BLOCK_N, HEAD_DIM])
    desc_k = _maybe_make_tensor_desc(desc_k, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1],
                                     block_shape=[BLOCK_N, HEAD_DIM])
    desc_o = _maybe_make_tensor_desc(desc_o, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1],
                                     block_shape=[BLOCK_M, HEAD_DIM])

    offset_y = off_z * (N_CTX * H) + off_h * N_CTX
    qo_offset_y = offset_y + start_m * BLOCK_M
    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    # load scales
    qk_scale = sm_scale
    qk_scale *= 1.44269504  # 1/log(2)
    # load q: it will stay in SRAM throughout
    q = desc_q.load([qo_offset_y, 0])
    # stage 1: off-band
    # For causal = True, STAGE = 3 and _attn_fwd_inner gets 1 as its STAGE
    # For causal = False, STAGE = 1, and _attn_fwd_inner gets 3 as its STAGE
    if STAGE & 1:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q,  #
                                        desc_k, desc_v,  #
                                        off_hz, dtype, start_m, qk_scale,  #
                                        BLOCK_M, HEAD_DIM, BLOCK_N,  #
                                        4 - STAGE, offs_m, offs_n, N_CTX,  #
                                        warp_specialize, IS_HOPPER)
    # stage 2: on-band
    if STAGE & 2:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q,  #
                                        desc_k, desc_v,  #
                                        off_hz, dtype, start_m, qk_scale,  #
                                        BLOCK_M, HEAD_DIM, BLOCK_N,  #
                                        2, offs_m, offs_n, N_CTX,  #
                                        warp_specialize, IS_HOPPER)
    # epilogue
    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + off_hz * N_CTX + offs_m
    tl.store(m_ptrs, m_i)
    desc_o.store([qo_offset_y, 0], acc.to(dtype))
```

---

## 反向传播预处理与核心算子（`_attn_bwd_*`）

FlashAttention-2 反向传播不保存 $O(N_{\text{CTX}}^2)$ 的注意力概率矩阵 $P$，而是利用前向保存的 $O$ 与逐行 log-sum-exp 标量 $M$，在片上动态重计算 $P_{ij} = 2^{\text{qk}_{ij} - M_i}$。整个反向传播由四个 Triton JIT 函数协作完成：

1. **`_attn_bwd_preprocess`**：预先逐行计算辅助标量 $\Delta_i = \sum_{d} O_{i,d} \cdot dO_{i,d}$，存入全局张量 `Delta`（即公式中的 $D_i$），避免在反向主循环中重复读取 $O$。
2. **`_attn_bwd_dkdv`**：固定 $K$、$V$ 块（`BLOCK_N1` 行）于 SRAM 中，沿 $M$ 维以 `BLOCK_M1` 为步长循环加载转置后的 $Q^T$ 与 $dO$，重计算 $P^T$，进而原地累加 $dV = \sum P^T dO$ 与 $dK = \sum dS^T Q$（要求 `BLOCK_N1 % BLOCK_M1 == 0`）。
3. **`_attn_bwd_dq`**：固定 $Q$、$dO$、$M$ 块（`BLOCK_M2` 行）于 SRAM 中，沿 $N$ 维以 `BLOCK_N2` 为步长循环加载 $K^T$ 与 $V^T$，重计算 $P$、$dP = dO V^T$、$dS = P \odot (dP - D)$，进而原地累加 $dQ = \sum dS \cdot K$（要求 `BLOCK_M2 % BLOCK_N2 == 0`）。由于外层已对输入 `K` 预乘了 $\text{sm\_scale} / \ln 2$，因此最后需要对 `dq` 乘以 `LN2`（$\ln 2$）以消除多余的 $1/\ln 2$ 系数。
4. **`_attn_bwd`**：统一调度内核。每个程序块 `pid = tl.program_id(0)` 依次完成两部分工作——先固定第 `pid` 个 $K,V$ 块（`start_n = pid * BLOCK_N1`）并分掩码对角块（步长缩减为 `MASK_BLOCK_M1 = BLOCK_M1 // BLK_SLICE_FACTOR`）与非掩码下三角块两段算完并写回 `DK`（乘以 `sm_scale`）和 `DV`；紧接着在同一个 CTA 内固定第 `pid` 个 $Q,dO$ 块（`start_m = pid * BLOCK_M2`），同样分掩码对角块与非掩码块两段算完并写回 `DQ`（乘以 `LN2`）。这种“按输出块固定、分两阶段独立循环”的组织彻底消除了全局显存上的原子加（Atomic Add）竞争。

```python
@triton.jit
def _attn_bwd_preprocess(O, DO,  #
                         Delta,  #
                         Z, H, N_CTX,  #
                         BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr  #
                         ):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    off_n = tl.arange(0, HEAD_DIM)
    # load
    o = tl.load(O + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :])
    do = tl.load(DO + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :]).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    # write-back
    tl.store(Delta + off_hz * N_CTX + off_m, delta)


# The main inner-loop logic for computing dK and dV.
@triton.jit
def _attn_bwd_dkdv(dk, dv,  #
                   Q, k, v, sm_scale,  #
                   DO,  #
                   M, D,  #
                   # shared by Q/K/V/DO.
                   stride_tok, stride_d,  #
                   H, N_CTX, BLOCK_M1: tl.constexpr,  #
                   BLOCK_N1: tl.constexpr,  #
                   HEAD_DIM: tl.constexpr,  #
                   # Filled in by the wrapper.
                   start_n, start_m, num_steps,  #
                   MASK: tl.constexpr):
    offs_m = start_m + tl.arange(0, BLOCK_M1)
    offs_n = start_n + tl.arange(0, BLOCK_N1)
    offs_k = tl.arange(0, HEAD_DIM)
    qT_ptrs = Q + offs_m[None, :] * stride_tok + offs_k[:, None] * stride_d
    do_ptrs = DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    # BLOCK_N1 must be a multiple of BLOCK_M1, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)
    curr_m = start_m
    step_m = BLOCK_M1
    for blk_idx in range(num_steps):
        qT = tl.load(qT_ptrs)
        # Load m before computing qk to reduce pipeline stall.
        offs_m = curr_m + tl.arange(0, BLOCK_M1)
        m = tl.load(M + offs_m)
        qkT = tl.dot(k, qT)
        pT = tl.math.exp2(qkT - m[None, :])
        # Autoregressive masking.
        if MASK:
            mask = (offs_m[None, :] >= offs_n[:, None])
            pT = tl.where(mask, pT, 0.0)
        do = tl.load(do_ptrs)
        # Compute dV.
        ppT = pT
        ppT = ppT.to(tl.float16)
        dv += tl.dot(ppT, do)
        # D (= delta) is pre-divided by ds_scale.
        Di = tl.load(D + offs_m)
        # Compute dP and dS.
        dpT = tl.dot(v, tl.trans(do)).to(tl.float32)
        dsT = pT * (dpT - Di[None, :])
        dsT = dsT.to(tl.float16)
        dk += tl.dot(dsT, tl.trans(qT))
        # Increment pointers.
        curr_m += step_m
        qT_ptrs += step_m * stride_tok
        do_ptrs += step_m * stride_tok
    return dk, dv


# the main inner-loop logic for computing dQ
@triton.jit
def _attn_bwd_dq(dq, q, K, V,  #
                 do, m, D,
                 # shared by Q/K/V/DO.
                 stride_tok, stride_d,  #
                 H, N_CTX,  #
                 BLOCK_M2: tl.constexpr,  #
                 BLOCK_N2: tl.constexpr,  #
                 HEAD_DIM: tl.constexpr,
                 # Filled in by the wrapper.
                 start_m, start_n, num_steps,  #
                 MASK: tl.constexpr):
    offs_m = start_m + tl.arange(0, BLOCK_M2)
    offs_n = start_n + tl.arange(0, BLOCK_N2)
    offs_k = tl.arange(0, HEAD_DIM)
    kT_ptrs = K + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    vT_ptrs = V + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    # D (= delta) is pre-divided by ds_scale.
    Di = tl.load(D + offs_m)
    # BLOCK_M2 must be a multiple of BLOCK_N2, otherwise the code wouldn't work.
    tl.static_assert(BLOCK_M2 % BLOCK_N2 == 0)
    curr_n = start_n
    step_n = BLOCK_N2
    for blk_idx in range(num_steps):
        kT = tl.load(kT_ptrs)
        vT = tl.load(vT_ptrs)
        qk = tl.dot(q, kT)
        p = tl.math.exp2(qk - m)
        # Autoregressive masking.
        if MASK:
            offs_n = curr_n + tl.arange(0, BLOCK_N2)
            mask = (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(mask, p, 0.0)
        # Compute dP and dS.
        dp = tl.dot(do, vT).to(tl.float32)
        ds = p * (dp - Di[:, None])
        ds = ds.to(tl.float16)
        # Compute dQ.
        # NOTE: We need to de-scale dq in the end, because kT was pre-scaled.
        dq += tl.dot(ds, tl.trans(kT))
        # Increment pointers.
        curr_n += step_n
        kT_ptrs += step_n * stride_tok
        vT_ptrs += step_n * stride_tok
    return dq


@triton.jit
def _attn_bwd(Q, K, V, sm_scale,  #
              DO,  #
              DQ, DK, DV,  #
              M, D,
              # shared by Q/K/V/DO.
              stride_z, stride_h, stride_tok, stride_d,  #
              H, N_CTX,  #
              BLOCK_M1: tl.constexpr,  #
              BLOCK_N1: tl.constexpr,  #
              BLOCK_M2: tl.constexpr,  #
              BLOCK_N2: tl.constexpr,  #
              BLK_SLICE_FACTOR: tl.constexpr,  #
              HEAD_DIM: tl.constexpr,  #
              CAUSAL: tl.constexpr):
    LN2: tl.constexpr = 0.6931471824645996  # = ln(2)

    bhid = tl.program_id(2)
    off_chz = (bhid * N_CTX).to(tl.int64)
    adj = (stride_h * (bhid % H) + stride_z * (bhid // H)).to(tl.int64)
    pid = tl.program_id(0)

    # offset pointers for batch/head
    Q += adj
    K += adj
    V += adj
    DO += adj
    DQ += adj
    DK += adj
    DV += adj
    M += off_chz
    D += off_chz

    # load scales
    offs_k = tl.arange(0, HEAD_DIM)

    start_n = pid * BLOCK_N1
    start_m = 0

    MASK_BLOCK_M1: tl.constexpr = BLOCK_M1 // BLK_SLICE_FACTOR
    offs_n = start_n + tl.arange(0, BLOCK_N1)

    dv = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)

    # load K and V: they stay in SRAM throughout the inner loop.
    k = tl.load(K + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
    v = tl.load(V + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)

    if CAUSAL:
        start_m = start_n
        num_steps = BLOCK_N1 // MASK_BLOCK_M1
        dk, dv = _attn_bwd_dkdv(dk, dv,  #
                                Q, k, v, sm_scale,  #
                                DO,  #
                                M, D,  #
                                stride_tok, stride_d,  #
                                H, N_CTX,  #
                                MASK_BLOCK_M1, BLOCK_N1, HEAD_DIM,  #
                                start_n, start_m, num_steps,  #
                                MASK=True,  #
                                )

        start_m += num_steps * MASK_BLOCK_M1

    # Compute dK and dV for non-masked blocks.
    num_steps = (N_CTX - start_m) // BLOCK_M1
    dk, dv = _attn_bwd_dkdv(  #
        dk, dv,  #
        Q, k, v, sm_scale,  #
        DO,  #
        M, D,  #
        stride_tok, stride_d,  #
        H, N_CTX,  #
        BLOCK_M1, BLOCK_N1, HEAD_DIM,  #
        start_n, start_m, num_steps,  #
        MASK=False,  #
    )

    dv_ptrs = DV + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dv_ptrs, dv)

    # Write back dK.
    dk *= sm_scale
    dk_ptrs = DK + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dk_ptrs, dk)

    # THIS BLOCK DOES DQ:
    start_m = pid * BLOCK_M2
    start_n = 0
    num_steps = N_CTX // BLOCK_N2

    MASK_BLOCK_N2: tl.constexpr = BLOCK_N2 // BLK_SLICE_FACTOR
    offs_m = start_m + tl.arange(0, BLOCK_M2)

    q = tl.load(Q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
    dq = tl.zeros([BLOCK_M2, HEAD_DIM], dtype=tl.float32)
    do = tl.load(DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)

    m = tl.load(M + offs_m)
    m = m[:, None]

    if CAUSAL:
        # Compute dQ for masked (diagonal) blocks.
        # NOTE: This code scans each row of QK^T backward (from right to left,
        # but inside each call to _attn_bwd_dq, from left to right), but that's
        # not due to anything important.  I just wanted to reuse the loop
        # structure for dK & dV above as much as possible.
        end_n = start_m + BLOCK_M2
        num_steps = BLOCK_M2 // MASK_BLOCK_N2
        dq = _attn_bwd_dq(dq, q, K, V,  #
                          do, m, D,  #
                          stride_tok, stride_d,  #
                          H, N_CTX,  #
                          BLOCK_M2, MASK_BLOCK_N2, HEAD_DIM,  #
                          start_m, end_n - num_steps * MASK_BLOCK_N2, num_steps,  #
                          MASK=True,  #
                          )
        end_n -= num_steps * MASK_BLOCK_N2
        # stage 2
        num_steps = end_n // BLOCK_N2
        start_n = end_n - num_steps * BLOCK_N2

    dq = _attn_bwd_dq(dq, q, K, V,  #
                      do, m, D,  #
                      stride_tok, stride_d,  #
                      H, N_CTX,  #
                      BLOCK_M2, BLOCK_N2, HEAD_DIM,  #
                      start_m, start_n, num_steps,  #
                      MASK=False,  #
                      )
    # Write back dQ.
    dq_ptrs = DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    dq *= LN2
    tl.store(dq_ptrs, dq)
```

---

## PyTorch Autograd 封装（`_attention`）

`_attention` 继承自 `torch.autograd.Function`，将 Triton 前向与反向内核无缝接入 PyTorch 自动微分图，并处理各硬件平台的启动参数与描述符构建：

- **形状约束**：校验 `HEAD_DIM_Q == HEAD_DIM_K == HEAD_DIM_V` 且 `HEAD_DIM_K ∈ {16, 32, 64, 128, 256}`。
- **主机端 vs 设备端 TMA 描述符分流**：在支持主机描述符的架构（SM90/SM100）且并非“Hopper + Warp Specialization”组合时，直接在主机端创建 `TensorDescriptor`（初始传入占位 `dummy_block = [1, 1]`，由 `_host_descriptor_pre_hook` 按 Autotune 配置覆写）；在 Hopper 开启 `warp_specialize` 时，显式回退至设备端描述符（`tl.make_tensor_descriptor`），并通过 `triton.set_allocator(alloc_fn)` 为设备端 TMA 描述符提供全局显存分配器。
- **架构专属调优参数**：
  - AMD HIP：`waves_per_eu = 3 if HEAD_DIM_K <= 64 else 2`，并开启 `allow_flush_denorm = True`；
  - Blackwell + `warp_specialize`：当 `HEAD_DIM_K == 128` 且为 `float16` 时设置 `maxnreg = 168`，其余情形设置 `maxnreg = 80`。
- **反向传播预缩放与启动**：将 `k` 预乘 `ctx.sm_scale * (1 / ln(2))` 得到 `arg_k`，先以 `PRE_BLOCK = 128` 启动 `_attn_bwd_preprocess` 计算 `delta`，再以 `BLOCK_M1=32, BLOCK_N1=128, BLOCK_M2=128, BLOCK_N2=32, BLK_SLICE_FACTOR=2, NUM_WARPS=4, NUM_STAGES=5` 启动 `_attn_bwd`。

```python
class _attention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale, warp_specialize=True):
        # shape constraints
        HEAD_DIM_Q, HEAD_DIM_K = q.shape[-1], k.shape[-1]
        # when v is in float8_e5m2 it is transposed.
        HEAD_DIM_V = v.shape[-1]
        assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
        assert HEAD_DIM_K in {16, 32, 64, 128, 256}
        o = torch.empty_like(q)
        stage = 3 if causal else 1
        extra_kern_args = {}
        # Tuning for AMD target
        if is_hip():
            waves_per_eu = 3 if HEAD_DIM_K <= 64 else 2
            extra_kern_args = {"waves_per_eu": waves_per_eu, "allow_flush_denorm": True}

        M = torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
        # Use device_descriptor for Hopper + warpspec.
        if supports_host_descriptor() and not (is_hopper() and warp_specialize):
            # Note that on Hopper we cannot perform a FP8 dot with a non-transposed second tensor
            y_dim = q.shape[0] * q.shape[1] * q.shape[2]

            dummy_block = [1, 1]
            desc_q = TensorDescriptor(q, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            if q.dtype == torch.float8_e5m2:
                desc_v = TensorDescriptor(v, shape=[q.shape[0] * q.shape[1] * HEAD_DIM_K, q.shape[2]],
                                          strides=[q.shape[2], 1], block_shape=dummy_block)
            else:
                desc_v = TensorDescriptor(v, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1],
                                          block_shape=dummy_block)
            desc_k = TensorDescriptor(k, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            desc_o = TensorDescriptor(o, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
        else:
            desc_q = q
            desc_v = v
            desc_k = k
            desc_o = o

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")

        triton.set_allocator(alloc_fn)

        def grid(META):
            return (triton.cdiv(q.shape[2], META["BLOCK_M"]), q.shape[0] * q.shape[1], 1)

        ctx.grid = grid
        if is_blackwell() and warp_specialize:
            if HEAD_DIM_K == 128 and q.dtype == torch.float16:
                extra_kern_args["maxnreg"] = 168
            else:
                extra_kern_args["maxnreg"] = 80
        _attn_fwd[grid](
            sm_scale, M,  #
            q.shape[0], q.shape[1],  #
            desc_q, desc_k, desc_v, desc_o,  #
            N_CTX=q.shape[2],  #
            HEAD_DIM=HEAD_DIM_K,  #
            FP8_OUTPUT=q.dtype == torch.float8_e5m2,  #
            STAGE=stage,  #
            warp_specialize=warp_specialize,  #
            IS_HOPPER=is_hopper(),  #
            **extra_kern_args)

        ctx.save_for_backward(q, k, v, o, M)
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM = HEAD_DIM_K
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        assert do.is_contiguous()
        assert q.stride() == k.stride() == v.stride() == o.stride() == do.stride()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH, N_HEAD, N_CTX = q.shape[:3]
        PRE_BLOCK = 128
        NUM_WARPS, NUM_STAGES = 4, 5
        BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
        BLK_SLICE_FACTOR = 2
        RCP_LN2 = 1.4426950408889634  # = 1.0 / ln(2)
        arg_k = k
        arg_k = arg_k * (ctx.sm_scale * RCP_LN2)
        PRE_BLOCK = 128
        assert N_CTX % PRE_BLOCK == 0
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        delta = torch.empty_like(M)
        _attn_bwd_preprocess[pre_grid](
            o, do,  #
            delta,  #
            BATCH, N_HEAD, N_CTX,  #
            BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM  #
        )
        grid = (N_CTX // BLOCK_N1, 1, BATCH * N_HEAD)
        _attn_bwd[grid](
            q, arg_k, v, ctx.sm_scale, do, dq, dk, dv,  #
            M, delta,  #
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),  #
            N_HEAD, N_CTX,  #
            BLOCK_M1=BLOCK_M1, BLOCK_N1=BLOCK_N1,  #
            BLOCK_M2=BLOCK_M2, BLOCK_N2=BLOCK_N2,  #
            BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,  #
            HEAD_DIM=ctx.HEAD_DIM,  #
            num_warps=NUM_WARPS,  #
            num_stages=NUM_STAGES,  #
            CAUSAL=ctx.causal,  #
        )

        return dq, dk, dv, None, None, None, None


attention = _attention.apply
```

---

## 数值正确性单元测试

测试套件包含两部分：

1. **`test_op`**：以 PyTorch 显式 `matmul + softmax + matmul` 为数学参考，对不同 `Z`、`H`、`N_CTX`、`HEAD_DIM`、`causal`、`warp_specialize`、`mode`（`fwd`/`bwd`）及精度（`triton-fp16`/`triton-fp8`）组合逐一比对前向输出 `O` 及反向梯度 `dQ`、`dK`、`dV`。注意 FP8 模式仅测试前向，且需先通过 `v.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)` 令 $V$ 在物理内存上按 `N_CTX` 维度连续排列（列主序转置布局）；同时针对 AMD CDNA2（`gfx90a`）已知的 FP16/BF16 GEMM 精度硬件特性将 `rtol` 放宽至 `1e-2`。
2. **`test_fp8_v_batch_head_descriptor`**：专门验证多批次（`Z=2`）、多头（`H=2`）下 FP8 转置 $V$ 描述符的批次-头偏移量 `off_hz * HEAD_DIM` 索引是否正确。

```python
TORCH_HAS_FP8 = hasattr(torch, 'float8_e5m2')


@pytest.mark.parametrize("Z", [1, 4])
@pytest.mark.parametrize("H", [2, 48])
@pytest.mark.parametrize("N_CTX", [128, 1024, (2 if is_hip() else 4) * 1024])
@pytest.mark.parametrize("HEAD_DIM", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("warp_specialize", [False, True] if is_blackwell() else [False])
@pytest.mark.parametrize("mode", ["fwd", "bwd"])
@pytest.mark.parametrize("provider", ["triton-fp16"] + (["triton-fp8"] if TORCH_HAS_FP8 else []))
@pytest.mark.enable_warmup
def test_op(Z, H, N_CTX, HEAD_DIM, causal, warp_specialize, mode, provider, dtype=torch.float16):
    if mode == "fwd" and "fp16" in provider:
        pytest.skip("Avoid running the forward computation twice.")
    if mode == "bwd" and "fp8" in provider:
        pytest.skip("Backward pass with FP8 is not supported.")
    torch.manual_seed(20)
    q = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_())
    k = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_())
    v = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_())
    sm_scale = 0.5
    # reference implementation
    ref_dtype = dtype
    if mode == "fwd" and "fp8" in provider:
        ref_dtype = torch.float32
    q = q.to(ref_dtype)
    k = k.to(ref_dtype)
    v = v.to(ref_dtype)
    M = torch.tril(torch.ones((N_CTX, N_CTX), device=DEVICE))
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    if causal:
        p[:, :, M == 0] = float("-inf")
    p = torch.softmax(p.float(), dim=-1)
    p = p.to(ref_dtype)
    # p = torch.exp(p)
    ref_out = torch.matmul(p, v).half()
    if mode == "bwd":
        dout = torch.randn_like(q)
        ref_out.backward(dout)
        ref_dv, v.grad = v.grad.clone(), None
        ref_dk, k.grad = k.grad.clone(), None
        ref_dq, q.grad = q.grad.clone(), None
    # triton implementation
    if mode == "fwd" and "fp8" in provider:
        q = q.to(torch.float8_e5m2)
        k = k.to(torch.float8_e5m2)
        v = v.permute(0, 1, 3, 2).contiguous()
        v = v.permute(0, 1, 3, 2)
        v = v.to(torch.float8_e5m2)
    tri_out = attention(q, k, v, causal, sm_scale, warp_specialize).half()
    if mode == "fwd":
        atol = 3 if "fp8" in provider else 1e-2
        torch.testing.assert_close(tri_out, ref_out, atol=atol, rtol=0)
        return
    tri_out.backward(dout)
    tri_dv, v.grad = v.grad.clone(), None
    tri_dk, k.grad = k.grad.clone(), None
    tri_dq, q.grad = q.grad.clone(), None
    # compare
    torch.testing.assert_close(tri_out, ref_out, atol=1e-2, rtol=0)
    rtol = 0.0
    # Relative tolerance workaround for known hardware limitation of CDNA2 GPU.
    # For details see https://pytorch.org/docs/stable/notes/numerical_accuracy.html#reduced-precision-fp16-and-bf16-gemms-and-convolutions-on-amd-instinct-mi200-devices
    if torch.version.hip is not None and triton.runtime.driver.active.get_current_target().arch == "gfx90a":
        rtol = 1e-2
    torch.testing.assert_close(tri_dv, ref_dv, atol=1e-2, rtol=rtol)
    torch.testing.assert_close(tri_dk, ref_dk, atol=1e-2, rtol=rtol)
    torch.testing.assert_close(tri_dq, ref_dq, atol=1e-2, rtol=rtol)


@pytest.mark.enable_warmup
def test_fp8_v_batch_head_descriptor():
    if not TORCH_HAS_FP8:
        pytest.skip("PyTorch does not have float8_e5m2")

    Z, H, N_CTX, HEAD_DIM = 2, 2, 128, 64
    torch.manual_seed(20)
    q = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE).normal_(0.0, 0.5)
    k = torch.empty_like(q).normal_(0.0, 0.5)
    v = torch.empty_like(q).normal_(0.0, 0.5)
    q = q.to(torch.float8_e5m2)
    k = k.to(torch.float8_e5m2)
    v = v.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2).to(torch.float8_e5m2)

    scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * 0.5
    ref_out = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    tri_out = attention(q, k, v, False, 0.5, False).float()

    torch.testing.assert_close(tri_out, ref_out, atol=0.125, rtol=0)
```

---

## 性能基准测试（Benchmark）与官方实测曲线

基准测试固定 `BATCH = 4`、`N_HEADS = 32`，扫描序列长度 `N_CTX ∈ {1024, 2048, 4096, 8192, 16384}`，并组合遍历 `HEAD_DIM ∈ {64, 128}`、`mode ∈ {"fwd", "bwd"}` 与 `causal ∈ {True, False}`（若环境中安装了 `flash_attn` 则同步加入 `Flash-2` 对比曲线；在 Blackwell 及 Hopper 非因果前向场景下还会额外展开 `warp_specialize ∈ {False, True}`）。

吞吐量按标准注意力有效浮点运算量（TFLOPS）折算：

- 单次矩阵乘浮点运算量：$\text{FLOPs}_{\text{matmul}} = 2 \cdot B \cdot H \cdot N_{\text{CTX}}^2 \cdot D$；
- 前向共 2 次矩阵乘（$QK^T$ 与 $PV$）：$\text{FLOPs}_{\text{fwd}} = 4 \cdot B \cdot H \cdot N_{\text{CTX}}^2 \cdot D$；
- 因果掩码下有效计算量减半（乘以 $0.5$）；
- 反向传播共 5 次等价矩阵乘（4 次梯度矩阵乘 $+ 1$ 次 $QK^T$ 重计算），故总 FLOPs 为前向的 $2.5$ 倍。

```python
try:
    from flash_attn.flash_attn_interface import \
        flash_attn_qkvpacked_func as flash_attn_func
    HAS_FLASH = True
except BaseException:
    HAS_FLASH = False

TORCH_HAS_FP8 = hasattr(torch, 'float8_e5m2')
BATCH, N_HEADS = 4, 32
# vary seq length for fixed head and batch=4
configs = []
for HEAD_DIM in [64, 128]:
    for mode in ["fwd", "bwd"]:
        for causal in [True, False]:
            # Enable warpspec for causal fwd on Hopper
            enable_ws = mode == "fwd" and (is_blackwell() or (is_hopper() and not causal))
            for warp_specialize in [False, True] if enable_ws else [False]:
                configs.append(
                    triton.testing.Benchmark(
                        x_names=["N_CTX"],
                        x_vals=[2**i for i in range(10, 15)],
                        line_arg="provider",
                        line_vals=["triton-fp16"] + (["triton-fp8"] if TORCH_HAS_FP8 else []) +
                        (["flash"] if HAS_FLASH else []),
                        line_names=["Triton [FP16]"] + (["Triton [FP8]"] if TORCH_HAS_FP8 else []) +
                        (["Flash-2"] if HAS_FLASH else []),
                        styles=[("red", "-"), ("blue", "-"), ("green", "-")],
                        ylabel="TFLOPS",
                        plot_name=
                        f"fused-attention-batch{BATCH}-head{N_HEADS}-d{HEAD_DIM}-{mode}-causal={causal}-warp_specialize={warp_specialize}",
                        args={
                            "H": N_HEADS,
                            "BATCH": BATCH,
                            "HEAD_DIM": HEAD_DIM,
                            "mode": mode,
                            "causal": causal,
                            "warp_specialize": warp_specialize,
                        },
                    ))


@triton.testing.perf_report(configs)
def bench_flash_attention(BATCH, H, N_CTX, HEAD_DIM, causal, warp_specialize, mode, provider, device=DEVICE):
    assert mode in ["fwd", "bwd"]
    dtype = torch.float16
    if "triton" in provider:
        q = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        k = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        v = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        if mode == "fwd" and "fp8" in provider:
            q = q.to(torch.float8_e5m2)
            k = k.to(torch.float8_e5m2)
            v = v.permute(0, 1, 3, 2).contiguous()
            v = v.permute(0, 1, 3, 2)
            v = v.to(torch.float8_e5m2)
        sm_scale = 1.3
        fn = lambda: attention(q, k, v, causal, sm_scale, warp_specialize)
        if mode == "bwd":
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)

    if provider == "flash":
        qkv = torch.randn((BATCH, N_CTX, 3, H, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        fn = lambda: flash_attn_func(qkv, causal=causal)
        if mode == "bwd":
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)
    flops_per_matmul = 2.0 * BATCH * H * N_CTX * N_CTX * HEAD_DIM
    total_flops = 2 * flops_per_matmul
    if causal:
        total_flops *= 0.5
    if mode == "bwd":
        total_flops *= 2.5  # 2.0(bwd) + 0.5(recompute)
    return total_flops * 1e-12 / (ms * 1e-3)


if __name__ == "__main__":
    # only works on post-Ampere GPUs right now
    bench_flash_attention.run(save_path=".", print_data=True)
```

### 官方文档实测性能图表（全部 8 组配置）

以下 8 张曲线图由 Triton 官方文档构建流水线执行上述基准测试脚本直接生成（`BATCH=4, N_HEADS=32`，横轴为序列长度 `N_CTX`，纵轴为算力吞吐 `TFLOPS`）。

| 图号 | 配置参数（`HEAD_DIM` / `mode` / `causal`） | 官方实测特征摘要 |
| --- | --- | --- |
| 图 1 | `d=64`, `fwd`, `causal=True` | FP16 从 ~112 攀升至 ~164 TFLOPS；FP8 从 ~80 攀升至 ~122 TFLOPS |
| 图 2 | `d=64`, `fwd`, `causal=False` | 非因果负载更均衡，FP16 起始即达 ~142 TFLOPS 并稳定至 ~159 TFLOPS |
| 图 3 | `d=64`, `bwd`, `causal=True` | 反向传播均以 FP16 执行，双曲线重合，从 ~54 攀升至 ~93 TFLOPS |
| 图 4 | `d=64`, `bwd`, `causal=False` | 双曲线重合，从 ~74 攀升至 ~94 TFLOPS |
| 图 5 | `d=128`, `fwd`, `causal=True` | 更高算术强度使 FP16 达 ~167 TFLOPS，FP8 达 ~136 TFLOPS |
| 图 6 | `d=128`, `fwd`, `causal=False` | FP16 从 ~143 攀升至 ~166 TFLOPS，FP8 稳定于 ~134 TFLOPS |
| 图 7 | `d=128`, `bwd`, `causal=True` | 固定 `NUM_STAGES=5` 在构建机 GPU 上触发寄存器溢出，吞吐降至 ~2.33–2.58 TFLOPS |
| 图 8 | `d=128`, `bwd`, `causal=False` | 与图 7 同因，吞吐稳定在 ~2.48–2.59 TFLOPS |

#### 第一组：`HEAD_DIM = 64`（前向与反向）

![官方基准图 1：fused-attention-batch4-head32-d64-fwd-causal=True（HEAD_DIM=64，前向，因果掩码；Triton FP16 最高约 164 TFLOPS，FP8 约 122 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_001.png)

![官方基准图 2：fused-attention-batch4-head32-d64-fwd-causal=False（HEAD_DIM=64，前向，无掩码；Triton FP16 在 1K–16K 序列长度维持 142–159 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_002.png)

![官方基准图 3：fused-attention-batch4-head32-d64-bwd-causal=True（HEAD_DIM=64，反向，因果掩码；FP16 与 FP8 配置在反向阶段均走 FP16 路径，最高约 93 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_003.png)

![官方基准图 4：fused-attention-batch4-head32-d64-bwd-causal=False（HEAD_DIM=64，反向，无掩码；最高约 94 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_004.png)

#### 第二组：`HEAD_DIM = 128`（前向与反向）

![官方基准图 5：fused-attention-batch4-head32-d128-fwd-causal=True（HEAD_DIM=128，前向，因果掩码；Triton FP16 最高约 167 TFLOPS，FP8 约 136 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_005.png)

![官方基准图 6：fused-attention-batch4-head32-d128-fwd-causal=False（HEAD_DIM=128，前向，无掩码；Triton FP16 最高约 166 TFLOPS，FP8 约 134 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_006.png)

![官方基准图 7：fused-attention-batch4-head32-d128-bwd-causal=True（HEAD_DIM=128，反向，因果掩码；固定高流水线深度导致寄存器溢出，文档构建机实测约 2.33–2.58 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_007.png)

![官方基准图 8：fused-attention-batch4-head32-d128-bwd-causal=False（HEAD_DIM=128，反向，无掩码；文档构建机实测约 2.48–2.59 TFLOPS）](/assets/images/sphx_glr_06-fused-attention_008.png)
