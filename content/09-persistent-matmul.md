本篇完整翻译并逐段解析 Triton 官方教程 `09-persistent-matmul.py`。该脚本系统性地展示了在现代 NVIDIA Hopper（SM90）与 Blackwell（SM100）GPU 架构上，使用 Triton 实现高性能矩阵乘法（GEMM）的完整演进路径——从常规指针版（Naive）、持久内核版（Persistent）、张量内存加速器版（TMA）、持久 TMA 版（含 Blackwell 2-CTA 协同变体）、Blackwell 硬件集群启动控制版（CLC TMA），直至设备端描述符持久版（Device-Side Tensor Descriptor Persistent），并结合 Proton 性能分析器与 cuBLAS/hipBLAS 及 PyTorch 原生实现进行 FP16 与 FP8 基准对比。

## 教程概述与运行方式

本脚本演示了使用 Triton 编写的多种持久内核（Persistent Kernel）矩阵乘法实现，涵盖常规分块（Naive）、持久调度（Persistent）、基于 TMA（Tensor Memory Accelerator，张量内存加速器）的异步访存，以及基于 CLC（Cluster Launch Control，集群启动控制）的 TMA 实现，其中包括面向 Blackwell 架构的双 CTA（Two-CTA）协同 TMA 变体。其中：

- **CLC 变体**需要计算能力（Compute Capability）$\ge 10.0$ 的 NVIDIA GPU（Blackwell 及以上架构）；
- 所有内核均支持 **FP16** 与 **FP8（`float8_e4m3fn`）** 两种数据类型，但 FP8 实现仅在计算能力 $\ge 9.0$（Hopper 及以上架构）的 CUDA 设备上可用；
- 脚本会在不同矩阵配置下对 Triton 各变体与 cuBLAS（或 AMD ROCm 平台的 hipBLAS）进行基准测试，并使用 Triton 内置的 **Proton** 性能分析器（`triton.profiler`）采集 TFLOPS 与毫秒级延迟指标；
- 用户可通过命令行参数灵活指定矩阵的 $K$ 维度范围、步长与数值精度。

```bash
# FP8 精度基准测试
python 09-persistent-matmul.py --prec fp8 --K_range 128 1024 --K_step 128

# FP16 精度基准测试（在支持的设备上自动包含 CLC 变体）
python 09-persistent-matmul.py --prec fp16 --K_range 128 1024 --K_step 128
```

<div class="callout" markdown="1">
**硬件共享内存提示（官方说明）**：当前本教程在共享内存容量较小的 GPU（例如消费级 RTX-4090）上可能会因超出共享内存上限而运行失败。教程中的分块尺寸（`128×256`、`num_stages=4` 等）主要面向 Hopper H100/H200（每 SM 228 KB SMEM）与 Blackwell B200（每 SM 228 KB SMEM + 256 KB 专用 TMEM）等数据中心级架构设计。
</div>

---

## 环境初始化、硬件能力探测与 Proton 元数据

脚本开篇完成了后端检测（CUDA vs HIP）、底层 BLAS 库（`CublasLt` / `HipblasLt`）与 32 MiB 工作区的初始化，并通过计算能力检查派生出一组布尔特性标志，用于在运行时精准裁剪当前 GPU 支持的内核变体：

| 特性标志 / 检测函数 | 触发条件 | 对应硬件架构与功能含义 |
| :--- | :--- | :--- |
| `supports_tma()` | CUDA 且 CC $\ge 9$ | Hopper (SM90) 及以上，支持硬件 TMA 异步多维张量拷贝 |
| `is_hopper()` | CC $== 9$ | 精确识别 Hopper 架构（用于隔离 Hopper 与 Blackwell 的调度差异） |
| `supports_ws()` | CUDA 且 CC $\ge 9$ | 支持 `warp_specialize=True` 异步 Warp 特化调度 |
| `supports_clc()` | CUDA 且 CC $\ge 10$ | Blackwell (SM100) 及以上，支持硬件 Cluster Launch Control 动态调度 |
| `HAS_TENSOR_DESC` | `supports_tma()` 且存在 `tl.make_tensor_descriptor` | 支持在内核设备端动态构建 TMA 张量描述符 |
| `HAS_HOST_TENSOR_DESC` | `supports_tma()` 且存在 `TensorDescriptor` | 支持在主机端构建 `TensorDescriptor` 并传入内核 |
| `HAS_TWO_CTA` | `HAS_HOST_TENSOR_DESC` 且 CC $== 10$ | Blackwell SM100 专属的 2-CTA 协同 TMA 与张量核执行（`num_ctas=2`） |

此外，`_matmul_launch_metadata` 作为 `@triton.jit(launch_metadata=...)` 的回调函数，在每次内核发射时自动向 Proton 注入带 `_2cta`、`_ws` 标识的规范名称，以及精确的浮点计算量 $2MNK$（标记为 `flops8` 或 `flops16`）与理论访存字节数 $\text{bytes\_per\_elem} \times (MK + NK + MN)$。

```python
import argparse
import itertools

import torch
import triton
import triton.language as tl
import triton.profiler as proton
from triton.tools.tensor_descriptor import TensorDescriptor
from contextlib import contextmanager

from typing import Optional


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


if is_cuda():
    from triton._C.libtriton import nvidia
    device_workspace = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    device_blas = nvidia.cublas.CublasLt(device_workspace)
elif is_hip():
    from triton._C.libtriton import amd
    device_workspace = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    device_blas = amd.hipblas.HipblasLt(device_workspace)
else:
    device_blas = None


def device_blas_name():
    return 'cuBLAS' if is_cuda() else 'hipBLAS'


def supports_tma():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def is_hopper():
    return torch.cuda.get_device_capability()[0] == 9


def supports_ws():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def supports_clc():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 10


def _matmul_launch_metadata(grid, kernel, args):
    ret = {}
    M, N, K, WS = args["M"], args["N"], args["K"], args.get("WARP_SPECIALIZE", False)
    ws_str = "_ws" if WS else ""
    cta_str = "_2cta" if kernel.num_ctas == 2 else ""
    ret["name"] = f"{kernel.name}{cta_str}{ws_str} [M={M}, N={N}, K={K}]"
    if "c_ptr" in args:
        bytes_per_elem = args["c_ptr"].element_size()
    else:
        bytes_per_elem = 1 if args["FP8_OUTPUT"] else 2
    ret[f"flops{bytes_per_elem * 8}"] = 2. * M * N * K
    ret["bytes"] = bytes_per_elem * (M * K + N * K + M * N)
    return ret


HAS_TENSOR_DESC = supports_tma() and hasattr(tl, "make_tensor_descriptor")
HAS_HOST_TENSOR_DESC = supports_tma() and hasattr(triton.tools.tensor_descriptor, "TensorDescriptor")
HAS_WARP_SPECIALIZE = supports_ws() and HAS_TENSOR_DESC
HAS_TMA_CLC = supports_clc() and HAS_HOST_TENSOR_DESC
HAS_TWO_CTA = HAS_HOST_TENSOR_DESC and torch.cuda.get_device_capability()[0] == 10
```

---

## 变体一：常规指针分块矩阵乘法（Naive Baseline）

第一个内核 `matmul_kernel` 是经典的一维网格分块 GEMM 实现（与 Tutorial 03 原理一致），作为整个脚本的正确性基准（`naive_result`）与性能基线：

1. **Autotune 搜索空间（`matmul_get_configs`）**：固定 `BLOCK_SIZE_M = 128` 与 `GROUP_SIZE_M = 8`，搜索 `BLOCK_SIZE_N ∈ {128, 256}`、`BLOCK_SIZE_K ∈ {64, 128}`、`num_stages ∈ {2, 3, 4}` 与 `num_warps ∈ {4, 8}` 的笛卡尔积（共 24 组配置），并支持传入可选的 `pre_hook`（供后续 TMA 变体动态回写块形状）。
2. **L2 Cache 分组重排（Swizzling）**：将一维 `pid` 按每组 `GROUP_SIZE_M × num_pid_n` 个输出块划分为超组（Super-grouping），优先沿 $M$ 方向推进，提高同一时间窗内并发执行的 CTA 在 L2 Cache 中复用 $A$、$B$ 分块的命中率。
3. **显式指针算术与对齐提示**：在 $M, N$ 维度使用 `tl.where` 将越界索引钳位至 0（防止 $A/B$ 加载越界访存），并通过 `tl.multiple_of` 与 `tl.max_contiguous` 向编译器声明块起始对齐与连续性；在 $K$ 维度循环中，使用带掩码的 `tl.load(..., mask=..., other=0.0)` 实现尾部零填充，累加至 FP32 `accumulator` 后转换为 `float8e4nv` 或 `float16` 并带掩码写回 `c_ptr`。
4. **启动网格**：发射 $\lceil M / B_M \rceil \times \lceil N / B_N \rceil$ 个独立程序实例，每个输出 Tile 对应一个 CTA。

```python
def matmul_get_configs(pre_hook=None):
    return [
        triton.Config({'BLOCK_SIZE_M': BM, 'BLOCK_SIZE_N': BN, "BLOCK_SIZE_K": BK, "GROUP_SIZE_M": 8}, num_stages=s,
                      num_warps=w, pre_hook=pre_hook)
        for BM in [128]
        for BN in [128, 256]
        for BK in [64, 128]
        for s in [2, 3, 4]
        for w in [4, 8]
    ]


@triton.autotune(
    configs=matmul_get_configs(),
    key=["M", "N", "K"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel(a_ptr, b_ptr, c_ptr,  #
                  M, N, K,  #
                  stride_am, stride_ak,  #
                  stride_bk, stride_bn,  #
                  stride_cm, stride_cn,  #
                  BLOCK_SIZE_M: tl.constexpr,  #
                  BLOCK_SIZE_N: tl.constexpr,  #
                  BLOCK_SIZE_K: tl.constexpr,  #
                  GROUP_SIZE_M: tl.constexpr,  #
                  ):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_m = pid_m * BLOCK_SIZE_M
    start_n = pid_n * BLOCK_SIZE_N

    offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
    offs_am = tl.where(offs_am < M, offs_am, 0)
    offs_bn = tl.where(offs_bn < N, offs_bn, 0)

    offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
    offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if (c_ptr.dtype.element_ty == tl.float8e4nv):
        c = accumulator.to(tl.float8e4nv)
    else:
        c = accumulator.to(tl.float16)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def matmul(a, b):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    M, K = a.shape
    K, N = b.shape
    dtype = a.dtype

    c = torch.empty((M, N), device=a.device, dtype=dtype)
    # 1D launch kernel where each block gets its own program.
    grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]), )
    matmul_kernel[grid](
        a, b, c,  #
        M, N, K,  #
        a.stride(0), a.stride(1),  #
        b.stride(0), b.stride(1),  #
        c.stride(0), c.stride(1),  #
    )
    return c
```

---

## 变体二：主机端 TMA 矩阵乘法（Host-Side TensorDescriptor）

从 Hopper（SM90）架构开始，GPU 内置了专用的硬件单元 **TMA（Tensor Memory Accelerator）**，能够直接依据二维/多维张量坐标执行全局显存与共享内存之间的异步块搬运，并在硬件层自动完成越界置零（Load）与越界丢弃（Store），彻底消除了内核中的逐元素指针生成与布尔掩码判断。

`matmul_kernel_tma` 及配套主机端代码引入了四项关键设计：

1. **Autotune `pre_hook` 动态回写描述符块形状（`matmul_tma_set_block_size_hook`）**：主机端创建 `TensorDescriptor.from_tensor(a, dummy_block)` 时，由于自动调优尚未选定最优的 `BLOCK_SIZE_M/N/K`，只能先填入占位块 `[1, 1]`；每当 Autotuner 尝试一组配置之前，都会触发 `pre_hook`，将真实的 `[BLOCK_M, BLOCK_K]`、`[BLOCK_N, BLOCK_K]` 以及（若启用 `EPILOGUE_SUBTILE` 则为 `[BLOCK_M, BLOCK_N // 2]`，否则为 `[BLOCK_M, BLOCK_N]`）回写到描述符的 `block_shape` 属性中。
2. **转置布局约定**：TMA 要求张量最内层维度在内存中连续且满足 16 字节对齐。因此传入 `matmul_tma` 的右矩阵 `b` 预先存储为形状 `(N, K)` 的连续转置布局（即 `b = b.T.contiguous()`），`b_desc.load([offs_bn, offs_k])` 每次沿连续的 $K$ 维加载 `[BLOCK_N, BLOCK_K]` 分块，再在寄存器/张量核指令层以 `tl.dot(a, b.T, accumulator)` 零拷贝完成转置点积。
3. **基于坐标的极简访存**：主循环中仅需传入起始二维坐标 `[offs_am, offs_k]` 与 `[offs_bn, offs_k]` 调用 `a_desc.load` / `b_desc.load`，输出时调用 `c_desc.store([offs_cm, offs_cn], c)`。
4. **Warp Specialization 接口**：内层循环采用 `tl.range(k_tiles, warp_specialize=WARP_SPECIALIZE)`，当 `WARP_SPECIALIZE=True` 时，编译器将 CTA 内的 Warp 拆分为异步数据加载（生产者）与张量核计算（消费者）两个专职角色。

```python
def matmul_tma_set_block_size_hook(nargs):
    EPILOGUE_SUBTILE = nargs.get("EPILOGUE_SUBTILE", False)
    BLOCK_M = nargs["BLOCK_SIZE_M"]
    BLOCK_N = nargs["BLOCK_SIZE_N"]
    BLOCK_K = nargs["BLOCK_SIZE_K"]
    nargs["a_desc"].block_shape = [BLOCK_M, BLOCK_K]
    nargs["b_desc"].block_shape = [BLOCK_N, BLOCK_K]
    if EPILOGUE_SUBTILE:
        nargs["c_desc"].block_shape = [BLOCK_M, BLOCK_N // 2]
    else:
        nargs["c_desc"].block_shape = [BLOCK_M, BLOCK_N]


@triton.autotune(
    configs=matmul_get_configs(pre_hook=matmul_tma_set_block_size_hook),
    key=["M", "N", "K", "WARP_SPECIALIZE"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_tma(a_desc, b_desc, c_desc,  #
                      M, N, K,  #
                      BLOCK_SIZE_M: tl.constexpr,  #
                      BLOCK_SIZE_N: tl.constexpr,  #
                      BLOCK_SIZE_K: tl.constexpr,  #
                      GROUP_SIZE_M: tl.constexpr,  #
                      FP8_OUTPUT: tl.constexpr,  #
                      WARP_SPECIALIZE: tl.constexpr,  #
                      ):
    dtype = tl.float8e4nv if FP8_OUTPUT else tl.float16

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)

    offs_am = pid_m * BLOCK_SIZE_M
    offs_bn = pid_n * BLOCK_SIZE_N

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in tl.range(k_tiles, warp_specialize=WARP_SPECIALIZE):
        offs_k = k * BLOCK_SIZE_K
        a = a_desc.load([offs_am, offs_k])
        b = b_desc.load([offs_bn, offs_k])
        accumulator = tl.dot(a, b.T, accumulator)

    c = accumulator.to(dtype)

    offs_cm = pid_m * BLOCK_SIZE_M
    offs_cn = pid_n * BLOCK_SIZE_N
    c_desc.store([offs_cm, offs_cn], c)


def matmul_tma(a, b, warp_specialize: bool):
    # Check constraints.
    assert a.shape[1] == b.shape[1], "Incompatible dimensions"  # b is transposed
    assert a.dtype == b.dtype, "Incompatible dtypes"

    M, K = a.shape
    N, K = b.shape
    dtype = a.dtype

    c = torch.empty((M, N), device=a.device, dtype=dtype)

    # A dummy block value that will be overwritten when we have the real block size
    dummy_block = [1, 1]
    a_desc = TensorDescriptor.from_tensor(a, dummy_block)
    b_desc = TensorDescriptor.from_tensor(b, dummy_block)
    c_desc = TensorDescriptor.from_tensor(c, dummy_block)

    def grid(META):
        BLOCK_M = META["BLOCK_SIZE_M"]
        BLOCK_N = META["BLOCK_SIZE_N"]
        return (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), )

    matmul_kernel_tma[grid](
        a_desc, b_desc, c_desc,  #
        M, N, K,  #
        FP8_OUTPUT=dtype == torch.float8_e4m3fn,  #
        WARP_SPECIALIZE=warp_specialize,  #
    )
    return c
```

---

## 变体三：持久矩阵乘法（指针版 Persistent Matmul）

在常规网格启动模式中，每个输出分块对应一个独立 CTA，硬件调度器按波次（Wave）将 CTA 派发到各 SM。这带来两方面开销：一是输出 Tile 总数不能整除 SM 数量时产生**波次量化（Wave Quantization）**尾波空转；二是前一个 Tile 的尾声（Epilogue，格式转换与写回）与下一个 Tile 的序幕（Prologue，数据预取）被 CTA 销毁与重建硬性隔断，无法重叠。

`matmul_kernel_persistent` 将启动网格大小固定为 `min(NUM_SMS, num_tiles)`，让每个 SM 上常驻一个持久 CTA，沿跨步 `NUM_SMS` 循环遍历其负责的全部输出 Tile：

- **辅助映射函数 `_compute_pid`**：将线性 `tile_id` 映射为带 L2 分组重排的二维块坐标 `(pid_m, pid_n)`；
- **循环展平（`flatten=True`）**：在外层 Tile 循环上调用 `tl.range(start_pid, num_tiles, NUM_SMS, flatten=True)`，指示编译器将外层 Tile 循环与内层 $K$ 归约循环展平为统一流水线，使当前 Tile 的尾声写回与下一个 Tile 的 $K=0$ 预取能够重叠执行；
- **双计数器解耦（`tile_id_c`）**：源代码中特别注释指出，当前 Blackwell 流水线编译器尚不能处理同一个归纳变量同时在序幕（Prologue）和尾声（Epilogue）中被引用，因此引入独立计数器 `tile_id_c = start_pid - NUM_SMS`，在 $K$ 循环结束后递增 `tile_id_c += NUM_SMS` 并重新计算写回坐标 `(pid_m, pid_n)` 作为规避与活区间解耦手段。

```python
@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.autotune(
    configs=matmul_get_configs(),
    key=["M", "N", "K"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_persistent(a_ptr, b_ptr, c_ptr,  #
                             M, N, K,  #
                             stride_am, stride_ak,  #
                             stride_bk, stride_bn,  #
                             stride_cm, stride_cn,  #
                             BLOCK_SIZE_M: tl.constexpr,  #
                             BLOCK_SIZE_N: tl.constexpr,  #
                             BLOCK_SIZE_K: tl.constexpr,  #
                             GROUP_SIZE_M: tl.constexpr,  #
                             NUM_SMS: tl.constexpr,  #
                             ):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    # NOTE: There is currently a bug in blackwell pipelining that means it can't handle a value being
    # used in both the prologue and epilogue, so we duplicate the counters as a work-around.
    tile_id_c = start_pid - NUM_SMS

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

            a = tl.load(a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0)
            accumulator = tl.dot(a, b, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if (c_ptr.dtype.element_ty == tl.float8e4nv):
            c = accumulator.to(tl.float8e4nv)
        else:
            c = accumulator.to(tl.float16)
        tl.store(c_ptrs, c, mask=c_mask)


def matmul_persistent(a, b):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
    M, K = a.shape
    K, N = b.shape
    dtype = a.dtype
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=dtype)
    # 1D launch kernel where each block gets its own program.
    grid = lambda META: (min(NUM_SMS, triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])), )
    matmul_kernel_persistent[grid](
        a, b, c,  #
        M, N, K,  #
        a.stride(0), a.stride(1),  #
        b.stride(0), b.stride(1),  #
        c.stride(0), c.stride(1),  #
        NUM_SMS=NUM_SMS,  #
    )
    return c
```

---

## 变体四：持久 TMA 矩阵乘法与 Blackwell 2-CTA 变体

`matmul_kernel_tma_persistent` 将**持久循环调度**、**主机端 TMA 异步搬运**、**Warp Specialization** 以及 **尾声子分块（Epilogue Subtiling）** 四项核心技术融合为一体：

1. **尾声子分块（`EPILOGUE_SUBTILE`）**：TMA 写回（`c_desc.store`）必须先将寄存器/TMEM 中的输出数据暂存（Stage）到共享内存，再由 TMA 引擎异步写入 HBM。若一次性写出完整的 `BLOCK_SIZE_M × BLOCK_SIZE_N` 块，会占据大量共享内存，挤压主循环多级缓冲的 `num_stages` 空间。启用 `EPILOGUE_SUBTILE=True` 后，内核通过 `tl.reshape` $\to$ `tl.permute` $\to$ `tl.split` 将累加器沿 $N$ 维等分为左右两半 `acc0` 与 `acc1`（各为 `BLOCK_SIZE_M × (BLOCK_SIZE_N // 2)`），分两次完成类型转换与 TMA 异步写回，使尾声共享内存占用直接减半。
2. **Warp Specialization 的架构说明**：代码注释注明，外层循环上的 `warp_specialize=WARP_SPECIALIZE` 配合 `flatten=True` 目前仅在 Blackwell 上完整生效；在较旧的 GPU（如 Hopper）上该组合会退回软件流水线（Software Pipelining）。
3. **Blackwell 2-CTA 协同变体（`matmul_kernel_tma_persistent_2cta`）**：通过直接复用 `matmul_kernel_tma_persistent.fn` 并传入 `num_ctas=2` 的自动调优配置，编译器会将 `BLOCK_SIZE_M` 自动倍增为 `128 * num_ctas = 256`，利用 Blackwell 的 2-CTA Cluster 硬件指令让相邻两个 SM 协同计算单个 `256 × BN` 大分块（共享 $B$ 操作数搬运与协同 MMA）。

```python
def matmul_tma_persistent_get_configs(pre_hook=None, num_ctas=1):
    return [
        triton.Config(
            {
                'BLOCK_SIZE_M': BM, 'BLOCK_SIZE_N': BN, "BLOCK_SIZE_K": BK, "GROUP_SIZE_M": 8, "EPILOGUE_SUBTILE":
                SUBTILE
            }, num_stages=s, num_warps=w, num_ctas=num_ctas, pre_hook=pre_hook)  #
        for BM in [128 * num_ctas]  #
        for BN in [128, 256]  #
        for BK in [64, 128]  #
        for s in ([2, 3, 4])  #
        for w in [4, 8]  #
        for SUBTILE in [True, False]  #
    ]


@triton.autotune(
    configs=matmul_tma_persistent_get_configs(pre_hook=matmul_tma_set_block_size_hook),
    key=["M", "N", "K", "WARP_SPECIALIZE"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_tma_persistent(a_desc, b_desc, c_desc,  #
                                 M, N, K,  #
                                 BLOCK_SIZE_M: tl.constexpr,  #
                                 BLOCK_SIZE_N: tl.constexpr,  #
                                 BLOCK_SIZE_K: tl.constexpr,  #
                                 GROUP_SIZE_M: tl.constexpr,  #
                                 FP8_OUTPUT: tl.constexpr,  #
                                 EPILOGUE_SUBTILE: tl.constexpr,  #
                                 NUM_SMS: tl.constexpr,  #
                                 WARP_SPECIALIZE: tl.constexpr,  #
                                 ):
    dtype = tl.float8e4nv if FP8_OUTPUT else tl.float16
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    tile_id_c = start_pid - NUM_SMS
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    # Enable warp specialization to leverage async warp scheduling in the GPU.
    # FIXME: This only works on Blackwell right now. On older GPUs, this will
    # use software pipelining.
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True, warp_specialize=WARP_SPECIALIZE):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K
            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_bn, offs_k])
            accumulator = tl.dot(a, b.T, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        offs_am_c = pid_m * BLOCK_SIZE_M
        offs_bn_c = pid_n * BLOCK_SIZE_N

        # Epilogue subtiling is a technique to break our computation and stores into multiple pieces
        # By subtiling we can reduce shared memory consumption by the epilogue and instead use that
        # memory to increase our stage count.
        # In this case we partition the accumulator into 2 BLOCK_SIZE_M x BLOCK_SIZE_N // 2 tensors
        if EPILOGUE_SUBTILE:
            acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
            acc = tl.permute(acc, (0, 2, 1))
            acc0, acc1 = tl.split(acc)
            c0 = acc0.to(dtype)
            c_desc.store([offs_am_c, offs_bn_c], c0)
            c1 = acc1.to(dtype)
            c_desc.store([offs_am_c, offs_bn_c + BLOCK_SIZE_N // 2], c1)
        else:
            accumulator = accumulator.to(dtype)
            c_desc.store([offs_am_c, offs_bn_c], accumulator)


matmul_kernel_tma_persistent_2cta = triton.autotune(
    configs=matmul_tma_persistent_get_configs(pre_hook=matmul_tma_set_block_size_hook, num_ctas=2),
    key=["M", "N", "K", "WARP_SPECIALIZE"],
)(matmul_kernel_tma_persistent.fn)
```

---

## 变体五：Blackwell CLC 硬件动态持久 TMA（Cluster Launch Control）

在传统手写持久内核（如变体三、四）中，开发者必须将启动网格缩减为 `NUM_SMS` 并手动维护静态跨步循环（`start_pid, num_tiles, NUM_SMS`）与双计数器 `tile_id_c`。而在 **Blackwell（SM100+）** 架构上，硬件新增了 **Cluster Launch Control（CLC）** 机制：

- 开发者在 `matmul_kernel_tma_clc` 中只需编写简洁的**单 Tile 内核代码**，并在主机端保持完整的逻辑网格大小 `(num_pid_m * num_pid_n, )`；
- 在内核启动时传入编译/启动选项 `clc=True`，Triton 编译器便会自动将该单 Tile 内核包裹进由硬件 CLC 驱动的持久化调度循环中——常驻 SM 的 CTA 通过异步取消尚未发射的待调度 CTA 块来动态“窃取”下一个 `tile_id`，既保留了持久内核的跨 Tile 流水线收益，又实现了动态负载均衡与极简的内核源码。

本节后半部分还给出了变体四的主机端封装函数 `matmul_tma_persistent`。注意当 `num_ctas=2` 时，每个逻辑程序实例（2-CTA Cluster）需要同时占用 2 个物理 SM，因此持久并发实例数必须除以 `num_ctas`：`NUM_SMS = multi_processor_count // num_ctas`。

```python
# Blackwell-only CLC scheduling keeps the full logical grid. The clc=True
# launch option makes the compiler wrap this one-tile kernel in the persistent
# CLC scheduling loop.
@triton.autotune(
    configs=matmul_tma_persistent_get_configs(pre_hook=matmul_tma_set_block_size_hook),
    key=["M", "N", "K", "WARP_SPECIALIZE"],
)
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_tma_clc(a_desc, b_desc, c_desc,  #
                          M, N, K,  #
                          BLOCK_SIZE_M: tl.constexpr,  #
                          BLOCK_SIZE_N: tl.constexpr,  #
                          BLOCK_SIZE_K: tl.constexpr,  #
                          GROUP_SIZE_M: tl.constexpr,  #
                          FP8_OUTPUT: tl.constexpr,  #
                          EPILOGUE_SUBTILE: tl.constexpr,  #
                          WARP_SPECIALIZE: tl.constexpr,  #
                          ):
    dtype = tl.float8e4nv if FP8_OUTPUT else tl.float16

    tile_id = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)

    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_SIZE_M
    offs_bn = pid_n * BLOCK_SIZE_N
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for ki in tl.range(k_tiles, warp_specialize=WARP_SPECIALIZE):
        offs_k = ki * BLOCK_SIZE_K
        a = a_desc.load([offs_am, offs_k])
        b = b_desc.load([offs_bn, offs_k])
        accumulator = tl.dot(a, b.T, accumulator)

    # Epilogue subtiling is a technique to break our computation and stores into multiple pieces
    # By subtiling we can reduce shared memory consumption by the epilogue and instead use that
    # memory to increase our stage count.
    # In this case we partition the accumulator into 2 BLOCK_SIZE_M x BLOCK_SIZE_N // 2 tensors
    if EPILOGUE_SUBTILE:
        acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
        acc = tl.permute(acc, (0, 2, 1))
        acc0, acc1 = tl.split(acc)
        c0 = acc0.to(dtype)
        c_desc.store([offs_am, offs_bn], c0)
        c1 = acc1.to(dtype)
        c_desc.store([offs_am, offs_bn + BLOCK_SIZE_N // 2], c1)
    else:
        accumulator = accumulator.to(dtype)
        c_desc.store([offs_am, offs_bn], accumulator)


def matmul_tma_clc(a, b, warp_specialize: bool):
    assert HAS_TMA_CLC, "CLC TMA requires an NVIDIA SM100+ GPU with tensor descriptor support"
    assert a.shape[1] == b.shape[1], "Incompatible dimensions"  # b is transposed
    assert a.dtype == b.dtype, "Incompatible dtypes"

    M, K = a.shape
    N, K = b.shape
    dtype = a.dtype
    c = torch.empty((M, N), device=a.device, dtype=dtype)

    dummy_block = [1, 1]
    a_desc = TensorDescriptor.from_tensor(a, dummy_block)
    b_desc = TensorDescriptor.from_tensor(b, dummy_block)
    c_desc = TensorDescriptor.from_tensor(c, dummy_block)

    def grid(META):
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]), )

    matmul_kernel_tma_clc[grid](
        a_desc, b_desc, c_desc,  #
        M, N, K,  #
        FP8_OUTPUT=dtype == torch.float8_e4m3fn,  #
        WARP_SPECIALIZE=warp_specialize,  #
        clc=True,  #
    )
    return c


def matmul_tma_persistent(a, b, warp_specialize: bool, num_ctas=1):
    assert num_ctas in (1, 2)
    assert num_ctas == 1 or HAS_TWO_CTA, "Two-CTA TMA requires Blackwell"
    # Check constraints.
    assert a.shape[1] == b.shape[1], "Incompatible dimensions"  # b is transposed
    assert a.dtype == b.dtype, "Incompatible dtypes"

    M, K = a.shape
    N, K = b.shape
    dtype = a.dtype

    c = torch.empty((M, N), device=a.device, dtype=dtype)

    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count // num_ctas

    # A dummy block value that will be overwritten when we have the real block size
    dummy_block = [1, 1]
    a_desc = TensorDescriptor.from_tensor(a, dummy_block)
    b_desc = TensorDescriptor.from_tensor(b, dummy_block)
    c_desc = TensorDescriptor.from_tensor(c, dummy_block)

    def grid(META):
        BLOCK_M = META["BLOCK_SIZE_M"]
        BLOCK_N = META["BLOCK_SIZE_N"]
        return (min(
            NUM_SMS,
            triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),
        ), )

    kernel = matmul_kernel_tma_persistent_2cta if num_ctas == 2 else matmul_kernel_tma_persistent
    kernel[grid](
        a_desc, b_desc, c_desc,  #
        M, N, K,  #
        FP8_OUTPUT=dtype == torch.float8_e4m3fn,  #
        NUM_SMS=NUM_SMS,  #
        WARP_SPECIALIZE=warp_specialize,  #
    )
    return c
```

---

## 变体六：设备端张量描述符持久矩阵乘法（Device-Side `tl.make_tensor_descriptor`）

主机端构建 `TensorDescriptor` 虽然避免了设备端创建开销，但在面对动态形状、MoE 分组矩阵或需配合 `torch.compile` 图捕获等场景时，主机端需要依赖 `pre_hook` 修改描述符对象。`matmul_kernel_descriptor_persistent` 展示了另一种更灵活的范式——直接向内核传入普通张量指针 `a_ptr, b_ptr, c_ptr`，并在设备端内核序幕内通过 `tl.make_tensor_descriptor` 构造 TMA 描述符：

1. **自定义全局内存分配器（`triton.set_allocator`）**：设备端构造的 TMA 张量映射表（`CUtensorMap`）需要驻留在全局显存缓冲区中。主机端 `matmul_descriptor_persistent` 通过 `triton.set_allocator(alloc_fn)` 注册一个基于 `torch.empty(..., dtype=torch.int8)` 的分配回调，供 Triton 运行时在发射内核前分配暂存缓冲区。
2. **Hopper 与 Blackwell 的 `FLATTEN` 兼容性处理**：在 Hopper 上启用 `warp_specialize=True` 时，当前编译器不支持同时开启循环展平（`flatten=True`），因此主机端设置 `flatten = False if (warp_specialize and is_hopper()) else True`。
3. **早期配置剪枝（`prune_invalid_configs`）**：通过 `@triton.autotune(..., prune_configs_by={'early_config_prune': prune_invalid_configs})` 过滤掉 `FLATTEN=False` 且 `EPILOGUE_SUBTILE=True` 的不兼容配置组合，防止编译或调优失败。
4. **无需 `pre_hook`**：由于 `block_shape` 直接在设备端内核中由 `tl.constexpr` 参数确定，因此不再需要 `matmul_tma_set_block_size_hook`。

```python
def prune_invalid_configs(configs, named_args, **kwargs):
    FLATTEN = kwargs["FLATTEN"]
    # Filter out configs where EPILOGUE_SUBTILE is true and HOPPER is true
    return [conf for conf in configs if not (conf.kwargs.get("EPILOGUE_SUBTILE", True) and FLATTEN is False)]


@triton.autotune(configs=matmul_tma_persistent_get_configs(), key=["M", "N", "K", "WARP_SPECIALIZE", "FLATTEN"],
                 prune_configs_by={'early_config_prune': prune_invalid_configs})
@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_descriptor_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    M,
    N,
    K,  #
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    EPILOGUE_SUBTILE: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    WARP_SPECIALIZE: tl.constexpr,  #
    FLATTEN: tl.constexpr,
):
    # Matmul using TMA and device-side descriptor creation
    dtype = c_ptr.dtype.element_ty
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    a_desc = tl.make_tensor_descriptor(
        a_ptr,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr,
        shape=[N, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
    )
    c_desc = tl.make_tensor_descriptor(
        c_ptr,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N if not EPILOGUE_SUBTILE else BLOCK_SIZE_N // 2],
    )

    # tile_id_c is used in the epilogue to break the dependency between
    # the prologue and the epilogue
    tile_id_c = start_pid - NUM_SMS
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=FLATTEN, warp_specialize=WARP_SPECIALIZE):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K
            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_bn, offs_k])
            accumulator = tl.dot(a, b.T, accumulator)

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid(tile_id_c, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS)
        offs_cm = pid_m * BLOCK_SIZE_M
        offs_cn = pid_n * BLOCK_SIZE_N

        if EPILOGUE_SUBTILE:
            acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
            acc = tl.permute(acc, (0, 2, 1))
            acc0, acc1 = tl.split(acc)
            c0 = acc0.to(dtype)
            c_desc.store([offs_cm, offs_cn], c0)
            c1 = acc1.to(dtype)
            c_desc.store([offs_cm, offs_cn + BLOCK_SIZE_N // 2], c1)
        else:
            c = accumulator.to(dtype)
            c_desc.store([offs_cm, offs_cn], c)


def matmul_descriptor_persistent(a, b, warp_specialize: bool):
    # Check constraints.
    assert a.shape[1] == b.shape[1], "Incompatible dimensions"  # b is transposed
    assert a.dtype == b.dtype, "Incompatible dtypes"

    M, K = a.shape
    N, K = b.shape
    dtype = a.dtype

    c = torch.empty((M, N), device=a.device, dtype=dtype)
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count

    # TMA descriptors require a global memory allocation
    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    # Hopper warpspec doesn't work with flatten
    flatten = False if (warp_specialize and is_hopper()) else True
    grid = lambda META: (min(NUM_SMS, triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])), )
    matmul_kernel_descriptor_persistent[grid](
        a,
        b,
        c,  #
        M,
        N,
        K,  #
        NUM_SMS=NUM_SMS,  #
        WARP_SPECIALIZE=warp_specialize,  #
        FLATTEN=flatten,
    )
    return c
```

---

## 基线封装、数值验证与 Proton 性能基准测试

脚本最后一部分构建了完整的验证与评测框架：

1. **厂商 BLAS 与 PyTorch 基线**：`device_blas_matmul` 调用 `CublasLt` / `HipblasLt`，`torch_matmul` 调用 `torch.matmul(a, b.T)`，两者均通过 `proton.scope(...)` 手动标注相同的 `bytes` 与 `flops` 元数据，以便与带 `launch_metadata` 的 Triton 内核在同一张 Hatchet 剖析树中横向对比。
2. **输入布局统一处理**：基准与验证函数统一将 `b` 构造为 `(N, K)` 的连续内存张量（`b = b.T.contiguous()`）。对于需要 `(K, N)` 形状的指针版内核（`matmul`、`matmul_persistent`），传入零拷贝转置视图 `b.T`（列主序，即 `stride_bk=1, stride_bn=K`）；对于 TMA 类内核、cuBLAS 与 `torch_matmul`，直接传入 `(N, K)` 连续张量 `b`。
3. **双规模数值验证（`validate`）**：
   - 先验证 `(32, 32, 32)` 小矩阵——其维度远小于 `BLOCK_SIZE_M=128`，专门用于检验各内核与 TMA 硬件的越界补零/丢弃边界逻辑；
   - 再验证 `(8192, 8192, K)` 大矩阵，以 `naive_result` 为参考，在 `atol=1.0`（适配 FP8/FP16 大 $K$ 累加误差）下逐一核对全部支持的内核与 `warp_specialize` 开关组合（Hopper 上跳过主机端描述符的 `warp_specialize=True` 组合）。
4. **Proton 性能剖析与树形输出**：`bench_fn` 先执行 `warmup_reps=10000` 次预热（同时完成 Autotune 搜索），再在 `proton_context()` 激活期内执行 `reps=10000` 次正式测量，最后由 `show_profile` 解析 `matmul.hatchet` 并打印各内核的 `tflop16/s`（或 `tflop8/s`）与 `time/ms` 指标树。

```python
def device_blas_matmul(a, b):
    # Check constraints.
    assert a.shape[1] == b.shape[1], "Incompatible dimensions"  # b is transposed
    M, K = a.shape
    N, K = b.shape
    dtype = a.dtype
    c = torch.empty((M, N), device=a.device, dtype=dtype)
    bytes_per_elem = a.element_size()
    flops_str = f"flops{bytes_per_elem * 8}"
    blas_name = device_blas_name()
    with proton.scope(f"{blas_name} [M={M}, N={N}, K={K}]",
                      {"bytes": bytes_per_elem * (M * K + N * K + M * N), flops_str: 2. * M * N * K}):
        device_blas.matmul(a, b, c)
    return c


def torch_matmul(a, b):
    M, K = a.shape
    N, K = b.shape
    bytes_per_elem = a.element_size()
    flops_str = f"flops{bytes_per_elem * 8}"
    with proton.scope(f"torch [M={M}, N={N}, K={K}]",
                      {"bytes": bytes_per_elem * (M * K + N * K + M * N), flops_str: 2. * M * N * K}):
        c = torch.matmul(a, b.T)
    return c


@contextmanager
def proton_context():
    proton.activate(0)
    try:
        yield
    finally:
        proton.deactivate(0)


def bench_fn(label, reps, warmup_reps, fn, *args):
    print(f"Benchmarking {label}: ...", end="")
    for _ in range(warmup_reps):
        fn(*args)
    with proton_context():
        for _ in range(reps):
            fn(*args)
    print(f"\rBenchmarking {label}: done")


def bench(K, dtype, reps=10000, warmup_reps=10000):
    M = 8192
    N = 8192
    a = torch.randn((M, K), device="cuda", dtype=torch.float16).to(dtype)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16).to(dtype)

    b = b.T.contiguous()

    if device_blas is not None:
        blas_name = device_blas_name()
        bench_fn(blas_name, reps, warmup_reps, device_blas_matmul, a, b)
    if dtype == torch.float16:
        bench_fn("torch", reps, warmup_reps, torch_matmul, a, b)
    bench_fn("naive", reps, warmup_reps, matmul, a, b.T)
    bench_fn("persistent", reps, warmup_reps, matmul_persistent, a, b.T)
    warp_specialize = [False, True] if HAS_WARP_SPECIALIZE else [False]
    for ws in warp_specialize:
        ws_str = "_ws" if ws else ""
        # disable on-host warpspec on Hopper
        if HAS_HOST_TENSOR_DESC and not (is_hopper() and ws):
            if HAS_TMA_CLC:
                bench_fn(f"clc_tma{ws_str}", reps, warmup_reps, lambda a, b: matmul_tma_clc(a, b, ws), a, b)
            bench_fn(f"tma_persistent{ws_str}", reps, warmup_reps, lambda a, b: matmul_tma_persistent(a, b, ws), a, b)
            bench_fn(f"tma{ws_str}", reps, warmup_reps, lambda a, b: matmul_tma(a, b, ws), a, b)
        if HAS_TWO_CTA and not ws:
            bench_fn("tma_persistent_2cta", reps, warmup_reps,
                     lambda a, b: matmul_tma_persistent(a, b, False, num_ctas=2), a, b)
        if HAS_TENSOR_DESC:
            bench_fn(f"descriptor_persistent{ws_str}", reps, warmup_reps,
                     lambda a, b: matmul_descriptor_persistent(a, b, ws), a, b)


def run_test(expect, fn, a, b, label, enabled=True):
    print(f"  {label}: ...", end="")
    if enabled:
        actual = fn(a, b)
        passed = torch.allclose(expect, actual.to(expect.dtype), atol=1.0)
        icon = "✅" if passed else "❌"
    else:
        icon = "⭕"
    print(f"\r  {label}: {icon}  ")


def validate(M, N, K, dtype):
    print(f"{M=}, {N=}, {K=}, verification naive vs: ")
    a = torch.randn((M, K), device="cuda", dtype=torch.float16).to(dtype)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16).to(dtype)
    b = b.T.contiguous()

    naive_result = matmul(a, b.T).to(torch.float16)
    run_test(naive_result, torch_matmul, a, b, "Torch", enabled=dtype == torch.float16)
    run_test(naive_result, device_blas_matmul, a, b, device_blas_name(), enabled=device_blas is not None)
    run_test(naive_result, matmul_persistent, a, b.T, "Persistent")
    kernels = [
        (matmul_tma, "TMA", HAS_HOST_TENSOR_DESC),
        (matmul_tma_clc, "CLC TMA", HAS_TMA_CLC),
        (matmul_tma_persistent, "TMA Persistent", HAS_HOST_TENSOR_DESC),
        (lambda a, b, ws: matmul_tma_persistent(a, b, ws, num_ctas=2), "TMA Persistent two-CTA", HAS_TWO_CTA),
        (matmul_descriptor_persistent, "Tensor Descriptor Persistent", HAS_TENSOR_DESC),
    ]
    warp_specialize = [False, True] if HAS_WARP_SPECIALIZE else [False]

    for (kernel, label, enabled), warp_specialize in itertools.product(kernels, warp_specialize):
        label = f"{label} (warp_specialize={warp_specialize})"
        # skip if hopper and warp_specialize and not on-device
        skipped = is_hopper() and warp_specialize and kernel != matmul_descriptor_persistent
        enabled = enabled and (not warp_specialize or HAS_TENSOR_DESC) and (not skipped)
        run_test(naive_result, lambda a, b: kernel(a, b, warp_specialize), a, b, label, enabled)
    print()


def show_profile(precision, profile_name):
    import triton.profiler.viewer as proton_viewer
    metric_names = ["time/ms"]
    if precision == 'fp8':
        metric_names = ["tflop8/s"] + metric_names
    elif precision == 'fp16':
        metric_names = ["tflop16/s"] + metric_names
    file_name = f"{profile_name}.hatchet"
    tree, metrics = proton_viewer.parse(metric_names, file_name)
    proton_viewer.print_tree(tree, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-K", type=int, required=False, default=512)
    parser.add_argument("--K_range", type=int, nargs=2)
    parser.add_argument("--K_step", type=int, default=512)
    parser.add_argument("--prec", type=str, choices=["fp8", "fp16"], default="fp16")
    args = parser.parse_args()

    if args.prec == 'fp8' and (not hasattr(torch, "float8_e4m3fn") or not is_cuda()):
        print("This example requires CUDA/HIP with fp8 support.")
    else:
        dtype = torch.float8_e4m3fn if args.prec == 'fp8' else torch.float16

        if args.K and args.K_range is None:
            args.K_range = [args.K, args.K]
            args.K_step = 1  # doesn't matter as long as it's not 0

        torch.manual_seed(0)

        validate(32, 32, 32, dtype)
        validate(8192, 8192, args.K_range[0], dtype)

        proton.start("matmul", hook="triton")
        proton.deactivate()
        for K in range(args.K_range[0], args.K_range[1] + 1, args.K_step):
            bench(K, dtype)
        proton.finalize()
        show_profile(args.prec, "matmul")
```
