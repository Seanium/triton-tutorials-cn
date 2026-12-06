本篇为 Triton 官方教程 `10-block-scaled-matmul.py` 的完整中文精译与源码逐段解析版。教程展示了在 NVIDIA Blackwell（Compute Capability 10+）第五代张量核与 AMD CDNA4（`gfx950`）矩阵核上，使用 Triton 实现通用块缩放矩阵乘法（Block-Scaled Matrix Multiplication）的完整工程范式，覆盖 OCP 微缩放协议（`MXFP4`、`MXFP8`）、NVIDIA `NVFP4` 格式及 `MXFP8 × MXFP4` 混合精度计算，并完整保留官方全部 770 行可执行源码。

## 教程概述与运行方式

本教程演示了一个面向 FP4 与 FP8 数据格式的通用块缩放矩阵乘法（Block-Scaled Matrix Multiplication）Triton 实现，同时兼容 NVIDIA 与 AMD GPU：

- **支持格式**：在 NVIDIA GPU 上支持 OCP 微缩放格式（OCP Microscaling Formats）中的 `mxfp4` 与 `mxfp8`、NVIDIA 的 `nvfp4` 以及混合精度 `mixed`（源码中已包含 `e4m3 × e2m1` 分支）；在 AMD GPU 上支持 `mxfp4`。
- **硬件加速**：在 NVIDIA 计算能力 10（Compute Capability 10，Blackwell 架构）及后续架构 GPU 上由**第五代张量核（Fifth-Generation Tensor Cores, `tcgen05`）**硬件加速；在 AMD GPU 上由 **CDNA4 矩阵核（Scaled MFMA）**硬件加速。
- **命令行接口**：用户可通过 `--format` 参数选择不同格式运行正确性验证，并通过指定矩阵维度与迭代步长进行 Proton 性能基准测试：

```bash
# FP4
python 10-block-scaled-matmul.py --format nvfp4
python 10-block-scaled-matmul.py --format mxfp4 --K_range 512 8192 --bench

# FP8
python 10-block-scaled-matmul.py --format mxfp8 --K_range 8192 16384 --K_step 2048 --bench

# 开启 Cluster Launch Control (CLC) 的 FP4
python 10-block-scaled-matmul.py --format nvfp4 --clc
```

> **注（官方说明）**：官方文件头注释提到“后续更新计划支持混合精度块缩放矩阵乘法”；在当前上游最新代码中，`--format mixed`（LHS 为 `mxfp8` 的 `e4m3`，RHS 为 `mxfp4` 的 `e2m1`）已经集成进 NVIDIA 内核与初始化流程。

---

## 背景知识：缩放因子预重排（Scale Preshuffling）

### NVIDIA GPU 上的缩放因子预重排

支持 PTX 8.7 及更高版本的 CUDA 设备可以使用硬件原生的块缩放矩阵乘法指令（`tcgen05.mma`）。为了在张量核 MMA 的高速内层循环中以最低延迟访问这些缩放因子（Scale Factors），必须确保分块缩放因子按照硬件访问模式存储在连续的内存布局中。

块缩放矩阵乘法张量核指令计算如下乘积：

$$
C = (A \cdot \text{scale}_a) \,@\, (B \cdot \text{scale}_b)
$$

其中 $\text{scale}_a$ 与 $\text{scale}_b$ 分别为矩阵 $A$ 与矩阵 $B$ 的分块缩放因子。在块缩放矩阵乘法下，每个缩放因子会被广播并乘以矩阵 $A$ 和 $B$ 中的一个元素向量（通常沿各自的 $K$ 轴方向）。单个缩放因子所广播覆盖的 $A$ 或 $B$ 元素个数称为**向量大小（Vector Size, `VEC_SIZE`）**：对于 OCP `MXFP8`/`MXFP4` 为 `32`，对于 NVIDIA `NVFP4` 为 `16`。

在线性行主序（Linear Row-Major）布局下，全局内存中的缩放因子张量形状为式 $[1]$：

$$
\text{scale}_a: \left(M,\; \frac{K}{\text{VEC\_SIZE}}\right), \qquad \text{scale}_b: \left(N,\; \frac{K}{\text{VEC\_SIZE}}\right) \tag{1}
$$

然而，为了避免非连续内存访问，将缩放因子存储为**打包块布局（Packed Block Layout）**会显著提升效率。对于左操作数矩阵（LHS）$A$，该 5D 布局由式 $[2]$ 给出：

$$
\left(\frac{M}{32 \times 4},\; \frac{K}{\text{VEC\_SIZE} \times 4},\; 32,\; 4,\; 4\right) \tag{2}
$$

通过这种布局，在沿 $K$ 分块迭代的高速内层循环中，针对矩阵 $A$ 的每一个 `BLOCK_M × BLOCK_K` 子块（Subtile），张量核 MMA 指令都可以沿 $M$ 轴连续访问一整块 128 行的缩放因子。

为了符合 Triton 语言中 `tl.dot_scaled` 的语义约定，缩放因子在主机/初始化阶段先按上述 5D 布局 $[2]$ 准备好，然后在核函数内被**逻辑转置并重塑（Logically Transposed and Reshaped）**为 `tl.dot_scaled` 所期望的 2D 布局 $[1]$（编译器会识别这一静态布局变换并将其折叠为硬件原生加载路径）。

关于缩放因子硬件布局的更详细规范，可参考 NVIDIA 官方文档：

1. PTX ISA 规范：[tcgen05 MMA Scale Factor A Layout 1x](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x)
2. cuBLAS 文档：[Block Scaling Factors Layout](https://docs.nvidia.com/cuda/cublas/#d-block-scaling-factors-layout)

### AMD GPU 上的缩放因子预重排

与 NVIDIA GPU 类似，采用 CDNA4 架构（`gfx950`）的 AMD GPU 通过缩放 MFMA 指令（Scaled MFMA Instructions）原生支持块缩放矩阵乘法。由于 CDNA4 仅支持 OCP 微缩放格式，每个缩放因子均为 8 位数值（`UE8M0`），对应缩放 $A$ 或 $B$ 操作数张量中的 32 个元素。

缩放因子存储为 8 位张量。由于 MFMA 属于 Warp（Wavefront）级指令，每个线程需要向 MFMA 指令提供固定集合的操作数。以形状为 `16×16×128` 的 MFMA 指令为例：

- 沿 $K$ 维度由 **4 个线程**共同贡献元素；
- 沿 $M$ 或 $N$ 维度由 **16 个线程**共同贡献元素。

从缩放张量的视角来看，即便 $K$ 维度在共享内存（LDS）中连续存储，由于不同线程间的数据交错，单个线程在 $K$ 维度上看到的自身所需缩放元素仍然是跨步（Strided）的。这种跨步访问限制了使用向量化内存指令加载缩放因子的能力。

因此，在 AMD CDNA4 上重组缩放张量的目标是：

1. **单线程内连续**：每个线程将 4 次 MFMA 运算所需的 4 个缩放因子值存储在连续内存位置中；
2. **相邻线程间合并**：连续编号的线程访问连续的内存地址，从而在绕过 LDS（Shared Memory）直接加载时改善全局内存合并访存（Global Memory Coalescing），这对“细长形（Skinny）”矩阵乘法尤为有利。

教程考虑两种 MFMA 非 $K$ 维度规格：`mfma_nonkdim = 16` 与 `mfma_nonkdim = 32`。在两种情形下，预重排的最小分块尺寸均为 `32×32×256`。例如，对于 `32×256` 的操作数子块，对应的缩放张量形状为 `32×8`（因为每个缩放因子覆盖沿 $K$ 方向的 32 个元素）。每个线程在每次 MFMA 操作中持有一个缩放因子，我们将 4 次不同 MFMA 操作对应的 4 个缩放因子紧邻打包在内存中：

- **情形 1：`mfma_scaled_16x16x128`**（打包顺序：`mfma_op_0, mfma_op_2, mfma_op_1, mfma_op_3`）：

```text
           K = 128       K = 128
       +------------+ +------------+
   M=16|  MFMA op 0 | |  MFMA op 1 |
       +------------+ +------------+
   M=16|  MFMA op 2 | |  MFMA op 3 |
       +------------+ +------------+
```

- **情形 2：`mfma_scaled_32x32x64`**（打包顺序：`mfma_op_0, mfma_op_1, mfma_op_2, mfma_op_3`）：

```text
           K=64     K=64     K=64     K=64
       +--------+ +--------+ +--------+ +--------+
   M=32| op 0   | | op 1   | | op 2   | | op 3   |
       +--------+ +--------+ +--------+ +--------+
```

---

## 依赖导入、后端能力探测与 Profiling 元数据

代码首先导入 `torch`、`triton`、`triton.language`、`triton.profiler as proton`，以及 Triton 提供的两个关键工具模块：

- `TensorDescriptor`：用于构造 TMA（Tensor Memory Accelerator）硬件张量描述符，负责高维张量与缩放因子块的异步加载及越界自动补零；
- `MXFP4Tensor`、`MXScaleTensor`、`fp8e8m0_to_float32`：来自 `triton.tools.mxfp`，用于生成 OCP 微缩放随机测试张量、将 FP4 按每字节 2 元素打包（`to_packed_tensor`）以及进行 `UE8M0` 缩放因子转换。

后端检测函数区分 NVIDIA SM100/SM110（含计算能力 `(10, 7)` 的 Rubin 架构判断 `is_rubin()`）与 AMD CDNA4（`gfx950`），并在支持的 NVIDIA 平台上通过 `nvidia.cublas.CublasLt` 初始化 32 MB 工作空间以运行 cuBLASLt 块缩放矩阵乘基线对比。`_matmul_launch_metadata` 为 Proton 分析器注入核函数名称后缀（`_mxfp8`、`_mixed`、`_nvfp4`、`_mxfp4`）以及精确浮点运算量 `2.0 * M * N * K`。

```python
import argparse

import torch
import triton
import triton.language as tl
import triton.profiler as proton
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor, fp8e8m0_to_float32


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def is_hip_cdna4():
    target = triton.runtime.driver.active.get_current_target()
    return target is not None and target.backend == 'hip' and target.arch == 'gfx950'


def supports_block_scaling():
    return (is_cuda() and torch.cuda.get_device_capability()[0] in [10, 11]) or is_hip_cdna4()


def is_rubin():
    return torch.cuda.get_device_capability() == (10, 7)


if is_cuda() and torch.cuda.get_device_capability()[0] in [10, 11]:
    from triton._C.libtriton import nvidia
    cublas_workspace = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    cublas = nvidia.cublas.CublasLt(cublas_workspace)
else:
    cublas = None


def _matmul_launch_metadata(grid, kernel, args):
    ret = {}
    M, N, K = args["M"], args["N"], args["K"]
    kernel_name = kernel.name
    if "ELEM_PER_BYTE_A" and "ELEM_PER_BYTE_B" and "VEC_SIZE" in args:
        if args["ELEM_PER_BYTE_A"] == 1 and args["ELEM_PER_BYTE_B"] == 1:
            kernel_name += "_mxfp8"
        elif args["ELEM_PER_BYTE_A"] == 1 and args["ELEM_PER_BYTE_B"] == 2:
            kernel_name += "_mixed"
        elif args["ELEM_PER_BYTE_A"] == 2 and args["ELEM_PER_BYTE_B"] == 2:
            if args["VEC_SIZE"] == 16:
                kernel_name += "_nvfp4"
            elif args["VEC_SIZE"] == 32:
                kernel_name += "_mxfp4"
    ret["name"] = f"{kernel_name} [M={M}, N={N}, K={K}]"
    ret["flops"] = 2.0 * M * N * K
    return ret
```

---

## NVIDIA Blackwell 块缩放矩阵乘内核与启动封装

`block_scaled_matmul_kernel` 是针对 NVIDIA SM100+ 的核心 Triton 内核，其关键设计包括：

1. **全 TMA 描述符访存**：输入数据 `a_desc`/`b_desc`、5D 缩放因子 `a_scale_desc`/`b_scale_desc` 与输出 `c_desc` 全部经由 `TensorDescriptor` 执行异步加载与存储。
2. **缩放因子 5D 逻辑反重排**：每次迭代从 5D TMA 描述符 `[1, rep_m, rep_k, 2, 256]` 加载出缩放块后，通过 `.reshape(rep_m, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // VEC_SIZE)` 将其逻辑映射回 `tl.dot_scaled` 所需的二维 `(BLOCK_M, BLOCK_K // VEC_SIZE)` 视图。
3. **`tl.dot_scaled` 多精度分发**：根据编译期常量 `ELEM_PER_BYTE_A` 与 `ELEM_PER_BYTE_B`，分别调用：
   - 混合精度（`MXFP8 × MXFP4`）：`tl.dot_scaled(a, scale_a, "e4m3", b.T, scale_b, "e2m1", accumulator)`；
   - 纯 FP4（`NVFP4` / `MXFP4`）：`tl.dot_scaled(a, scale_a, "e2m1", b.T, scale_b, "e2m1", accumulator)`；
   - 纯 FP8（`MXFP8`）：`tl.dot_scaled(a, scale_a, "e4m3", b.T, scale_b, "e4m3", accumulator)`。
4. **软件流水线与 CLC 调度**：外层封装 `block_scaled_matmul` 接受 `clc=False` 参数；当启用 Cluster Launch Control（`--clc`）时，流水线级数被限制为 `min(num_stages, 3)`。同时内层循环通过 `disallow_acc_multi_buffer` 控制 TMEM 累加器是否多缓冲。

```python
@triton.jit(launch_metadata=_matmul_launch_metadata)
def block_scaled_matmul_kernel(  #
        a_desc,  #
        a_scale_desc,  #
        b_desc,  #
        b_scale_desc,  #
        c_desc,  #
        M: tl.constexpr,  #
        N: tl.constexpr,  #
        K: tl.constexpr,  #
        output_type: tl.constexpr,  #
        ELEM_PER_BYTE_A: tl.constexpr,  #
        ELEM_PER_BYTE_B: tl.constexpr,  #
        VEC_SIZE: tl.constexpr,  #
        BLOCK_M: tl.constexpr,  #
        BLOCK_N: tl.constexpr,  #
        BLOCK_K: tl.constexpr,  #
        rep_m: tl.constexpr,  #
        rep_n: tl.constexpr,  #
        rep_k: tl.constexpr,  #
        NUM_STAGES: tl.constexpr,  #
        disallow_acc_multi_buffer: tl.constexpr,  #
):  #
    if output_type == 0:
        output_dtype = tl.float32
    elif output_type == 1:
        output_dtype = tl.float16
    elif output_type == 2:
        output_dtype = tl.float8e4nv

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = pid_m * BLOCK_M
    offs_bn = pid_n * BLOCK_N
    offs_k_a = 0
    offs_k_b = 0
    offs_scale_m = pid_m * rep_m
    offs_scale_n = pid_n * rep_n
    offs_scale_k = 0

    MIXED_PREC: tl.constexpr = ELEM_PER_BYTE_A == 1 and ELEM_PER_BYTE_B == 2

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES,
                      disallow_acc_multi_buffer=disallow_acc_multi_buffer):
        a = a_desc.load([offs_am, offs_k_a])
        b = b_desc.load([offs_bn, offs_k_b])
        scale_a = a_scale_desc.load([0, offs_scale_m, offs_scale_k, 0, 0])
        scale_b = b_scale_desc.load([0, offs_scale_n, offs_scale_k, 0, 0])

        scale_a = scale_a.reshape(rep_m, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // VEC_SIZE)
        scale_b = scale_b.reshape(rep_n, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BLOCK_N, BLOCK_K // VEC_SIZE)

        if MIXED_PREC:
            accumulator = tl.dot_scaled(a, scale_a, "e4m3", b.T, scale_b, "e2m1", accumulator)
        elif ELEM_PER_BYTE_A == 2 and ELEM_PER_BYTE_B == 2:
            accumulator = tl.dot_scaled(a, scale_a, "e2m1", b.T, scale_b, "e2m1", accumulator)
        else:
            accumulator = tl.dot_scaled(a, scale_a, "e4m3", b.T, scale_b, "e4m3", accumulator)

        offs_k_a += BLOCK_K // ELEM_PER_BYTE_A
        offs_k_b += BLOCK_K // ELEM_PER_BYTE_B
        offs_scale_k += rep_k

    c_desc.store([offs_am, offs_bn], accumulator.to(output_dtype))


def block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, dtype_dst, M, N, K, rep_m, rep_n, rep_k, configs,
                        clc=False):
    output = torch.empty((M, N), dtype=dtype_dst, device="cuda")
    if dtype_dst == torch.float32:
        dtype_dst = 0
    elif dtype_dst == torch.float16:
        dtype_dst = 1
    elif dtype_dst == torch.float8_e4m3fn:
        dtype_dst = 2
    else:
        raise ValueError(f"Unsupported dtype: {dtype_dst}")

    BLOCK_M = configs["BLOCK_SIZE_M"]
    BLOCK_N = configs["BLOCK_SIZE_N"]
    c_desc = TensorDescriptor.from_tensor(output, [BLOCK_M, BLOCK_N])

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    num_stages = configs["num_stages"]
    if clc:
        num_stages = min(num_stages, 3)
    block_scaled_matmul_kernel[grid](
        a_desc,
        a_scale_desc,
        b_desc,
        b_scale_desc,
        c_desc,
        M,
        N,
        K,
        dtype_dst,
        configs["ELEM_PER_BYTE_A"],
        configs["ELEM_PER_BYTE_B"],
        configs["VEC_SIZE"],
        configs["BLOCK_SIZE_M"],
        configs["BLOCK_SIZE_N"],
        configs["BLOCK_SIZE_K"],
        rep_m,
        rep_n,
        rep_k,
        num_stages,
        disallow_acc_multi_buffer=configs["disallow_acc_multi_buffer"],
        clc=clc,
    )
    return output
```

---

## cuBLAS 基线封装与 NVIDIA 张量/缩放因子初始化

### cuBLASLt 块缩放矩阵乘基线

`cublas_block_scaled_matmul` 封装了 NVIDIA cuBLASLt 提供的原生块缩放矩阵乘法接口（截至 CUDA 13.1 支持 `mxfp8` 与 `nvfp4`）：

- 对于 `mxfp8`：$A$ 形状为 `(M, K)`、$B$ 形状为 `(N, K)`，均为 `FP8 E4M3`；缩放因子为展平的 `E8M0` 张量；输出为 `FP16` 的 `(M, N)` 矩阵。
- 对于 `nvfp4`：$A$ 形状为 `(M, K // 2)`、$B$ 形状为 `(N, K // 2)`，类型为 `uint8`（每字节打包 2 个 FP4 元素）；缩放因子为 cuBLAS 布局的 `FP8 E4M3`（逻辑维度 `(M, K // 16)` 与 `(N, K // 16)`）；输出为 `FP16` 的 `(M, N)` 矩阵。

### 数据、5D TMA 缩放描述符与参考解构造

`initialize_block_scaled` 完成了四个核心准备工作：

1. **右操作数（RHS）列主序约束**：类似于 Hopper 的 `wgmma` 对称 FP8 指令，Blackwell 的 `tcgen05.mma` 在使用 FP4 操作数时要求 RHS 为列主序（Col-Major）布局。为了满足 `tl.dot_scaled` 期望的 `(M, K) × (K, N)` 语义，代码先以 `(N, K)` 生成 `b_ref` 并沿 $K$ 维打包为 FP4，再在核函数内对其进行逻辑转置 `b.T`。若其中一个操作数为 FP8，与 Hopper 不同，Blackwell 同时支持行主序与列主序的 RHS；在混合精度下，FP4 RHS 虽可采用行主序或列主序，但出于性能考量推荐使用列主序，且若如本教程般使用 TMA 加载 FP4 RHS，则**必须**为列主序。
2. **缩放因子类型选择**：`nvfp4` 使用 `torch.float8_e4m3fn`；`mxfp4`、`mxfp8` 与 `mixed` 使用 `MXScaleTensor`（底层 `uint8` 编码的 `UE8M0`）。
3. **5D TMA 缩放描述符优化**：原始 4D 形状 `[M // 128, K // VEC_SIZE // 4, 32, 16]` 被重塑为 5D `[1, M // 128, K // VEC_SIZE // 4, 2, 256]`，对应的 TMA Block 形状为 `[1, rep_m, rep_k, 2, 256]`。将内层 `32 × 16` 合并重构为 `2 × 256`（同样为 512 字节）后，TMA 引擎可发出更宽的访存事务以充分复用 L2 缓存，避免像 `32×16×u8` 那样产生大量细碎的 16 字节消息。
4. **高精度参考解验证**：当 `compute_reference=True` 时，利用 `unpack_scale` 将打包布局反解回二维，沿 $K$ 维用 `repeat_interleave(VEC_SIZE, dim=1)` 广播缩放因子，在 `float32` 下计算黄金参考矩阵 `torch.matmul(a_ref * a_scale_ref, b_ref * b_scale_ref)`。

```python
def cublas_block_scaled_matmul(a, a_scale, b, b_scale, block_scale_type="mxfp8"):
    """
    cuBLAS block-scaled matmul baseline.

    Args:
        a: Input matrix A
            - For mxfp8: (M, K) in FP8 E4M3
            - For nvfp4: (M, K//2) in uint8 packed FP4 (2 elements per byte)
        a_scale: Scale factors for A
            - For mxfp8: E8M0 scales (flattened)
            - For nvfp4: FP8 E4M3 scales in cublas layout (M, K//16)
        b: Input matrix B
            - For mxfp8: (N, K) in FP8 E4M3
            - For nvfp4: (N, K//2) in uint8 packed FP4 (2 elements per byte)
        b_scale: Scale factors for B
            - For mxfp8: E8M0 scales (flattened)
            - For nvfp4: FP8 E4M3 scales in cublas layout (N, K//16)
        block_scale_type: Format type ("mxfp8" or "nvfp4")

    Returns:
        output: Result matrix (M, N) in FP16
    """
    M, K_a = a.shape
    N, K_b = b.shape

    if block_scale_type == "mxfp8":
        assert K_a == K_b, "K dimensions must match"
        assert a.dtype == torch.float8_e4m3fn, "Only FP8 E4M3 inputs supported for mxfp8"
        assert b.dtype == torch.float8_e4m3fn, "Only FP8 E4M3 inputs supported for mxfp8"
        # MXFP8 cuBLAS outputs FP16
        output = torch.empty((M, N), dtype=torch.float16, device="cuda")
        cublas.block_scaled_matmul_mxfp8(a, b, output, a_scale, b_scale)
    elif block_scale_type == "nvfp4":
        # For packed FP4, K_a and K_b are in bytes (K = K_a * 2 in elements)
        assert K_a == K_b, "K dimensions must match"
        assert a.dtype == torch.uint8, "Only uint8 packed FP4 inputs supported for nvfp4"
        assert b.dtype == torch.uint8, "Only uint8 packed FP4 inputs supported for nvfp4"
        # NVFP4 cuBLAS outputs FP16
        output = torch.empty((M, N), dtype=torch.float16, device="cuda")
        cublas.block_scaled_matmul_nvfp4(a, b, output, a_scale, b_scale)
    else:
        raise ValueError(f"Unsupported block_scale_type: {block_scale_type}")

    return output


def initialize_block_scaled(M, N, K, block_scale_type="nvfp4", compute_reference=False):
    BLOCK_M = 128
    BLOCK_N = 256
    BLOCK_K = 256 if "fp4" in block_scale_type else 128
    VEC_SIZE = 16 if block_scale_type == "nvfp4" else 32
    assert block_scale_type in ["nvfp4", "mxfp4", "mxfp8", "mixed"], f"Invalid block scale type: {block_scale_type}"
    ELEM_PER_BYTE_A = 2 if "fp4" in block_scale_type else 1
    ELEM_PER_BYTE_B = 1 if block_scale_type == "mxfp8" else 2

    device = "cuda"
    a_ref = MXFP4Tensor(size=(M, K), device=device).random()
    # Similar to Hopper's wgmma symmetric fp8 instruction, the RHS is expected
    # to be in col-major layout for Blackwell's tcgen05.mma when using fp4 operands.
    # To conform to the expected semantics of tl.dot_scaled, (M, K) x (K, N),
    # the data is generated in col-major layout, packed along K for fp4, and then
    # logically transposed. Note that if one operand is of fp8 precision, unlike Hopper,
    # Blackwell supports both row-major and col-major layouts for the RHS matrix.
    # For the mixed-precision case, the fp4 RHS can be either in row or col-major layout.
    # But for performance reason, it is recommended to use col-major layout. If TMA is used
    # for the fp4 RHS operand load in mixed-precision dot, as in this tutorial, it must be
    # in col-major layout.
    b_ref = MXFP4Tensor(size=(N, K), device=device).random()
    if block_scale_type in ["mxfp8", "mixed"]:
        a_ref = a_ref.to(torch.float32)
        a = a_ref.to(torch.float8_e4m3fn)
    else:
        # Pack two fp4 elements per byte along K
        a = a_ref.to_packed_tensor(dim=1)

    if block_scale_type == "mxfp8":
        b_ref = b_ref.to(torch.float32)
        b = b_ref.to(torch.float8_e4m3fn)
    else:
        b = b_ref.to_packed_tensor(dim=1)

    b_ref = b_ref.to(torch.float32).T

    a_desc = TensorDescriptor.from_tensor(a, [BLOCK_M, BLOCK_K // ELEM_PER_BYTE_A])
    b_desc = TensorDescriptor.from_tensor(b, [BLOCK_N, BLOCK_K // ELEM_PER_BYTE_B])

    a_scale_shape = [M // 128, K // VEC_SIZE // 4, 32, 16]
    b_scale_shape = [N // 128, K // VEC_SIZE // 4, 32, 16]
    epsilon = 1e-8
    a_scale = torch.rand(a_scale_shape, device=device) + epsilon
    b_scale = torch.rand(b_scale_shape, device=device) + epsilon

    # Store original scales for cublas nvfp4 before any layout conversion.
    # For cublas nvfp4, the scales are in the original 4D layout.
    a_scale_orig = a_scale.clone()
    b_scale_orig = b_scale.clone()

    if block_scale_type == "nvfp4":
        a_scale = a_scale.to(torch.float8_e4m3fn)
        b_scale = b_scale.to(torch.float8_e4m3fn)
        a_scale_ref = a_scale
        b_scale_ref = b_scale
    elif block_scale_type in ["mxfp4", "mxfp8", "mixed"]:
        a_scale_ref = MXScaleTensor(a_scale)
        b_scale_ref = MXScaleTensor(b_scale)
        a_scale = a_scale_ref.data
        b_scale = b_scale_ref.data

    rep_m = BLOCK_M // 128
    rep_n = BLOCK_N // 128
    rep_k = BLOCK_K // VEC_SIZE // 4

    # Use 5D TMA descriptor [1, rep_m, rep_k, 2, 256] with uint8 elements.
    # With 256 elements we better utilize the L2 and don't require the TMA
    # engine to emit many small messages (16B) messages as with 32x16xu8.
    a_scale_block_shape = [1, rep_m, rep_k, 2, 256]
    b_scale_block_shape = [1, rep_n, rep_k, 2, 256]
    a_scale = a_scale.reshape(1, a_scale_shape[0], a_scale.shape[1], 2, 256)
    b_scale = b_scale.reshape(1, b_scale_shape[0], b_scale.shape[1], 2, 256)
    a_scale_desc = TensorDescriptor.from_tensor(a_scale, block_shape=a_scale_block_shape)
    b_scale_desc = TensorDescriptor.from_tensor(b_scale, block_shape=b_scale_block_shape)

    reference = None
    if compute_reference:
        a_scale_ref = a_scale_ref.to(torch.float32)
        b_scale_ref = b_scale_ref.to(torch.float32)

        def unpack_scale(packed):
            packed = packed.reshape(*packed.shape[:-2], 32, 4, 4)
            num_chunk_m, num_chunk_k, _, _, _ = packed.shape
            return packed.permute(0, 3, 2, 1, 4).reshape(num_chunk_m * 128, num_chunk_k * 4).contiguous()

        a_scale_ref = unpack_scale(a_scale_ref).repeat_interleave(VEC_SIZE, dim=1)[:M, :K]
        b_scale_ref = unpack_scale(b_scale_ref).repeat_interleave(VEC_SIZE, dim=1).T.contiguous()[:K, :N]
        reference = torch.matmul(a_ref.to(torch.float32) * a_scale_ref, b_ref * b_scale_ref)

    if is_rubin():
        num_stages = 6
    else:
        num_stages = 4

    configs = {
        "BLOCK_SIZE_M": BLOCK_M,
        "BLOCK_SIZE_N": BLOCK_N,
        "BLOCK_SIZE_K": BLOCK_K,
        "num_stages": num_stages,
        "ELEM_PER_BYTE_A": ELEM_PER_BYTE_A,
        "ELEM_PER_BYTE_B": ELEM_PER_BYTE_B,
        "VEC_SIZE": VEC_SIZE,
        "disallow_acc_multi_buffer": not is_rubin(),
    }

    # Flatten scales for cuBLAS
    if block_scale_type == "mxfp8":
        a_scale_cublas = a_scale.contiguous().flatten()
        b_scale_cublas = b_scale.contiguous().flatten()
    elif block_scale_type == "nvfp4":
        a_scale_orig = a_scale_orig.to(torch.float8_e4m3fn)
        b_scale_orig = b_scale_orig.to(torch.float8_e4m3fn)
        a_scale_cublas = a_scale_orig.contiguous().flatten()
        b_scale_cublas = b_scale_orig.contiguous().flatten()
    else:
        a_scale_cublas = None
        b_scale_cublas = None

    return a_desc, a_scale_desc, b_desc, b_scale_desc, rep_m, rep_n, rep_k, configs, reference, a, b, a_scale_cublas, b_scale_cublas
```

---

## NVIDIA 正确性验证与 Proton 性能基准测试

`validate_block_scaled` 在 `FP16` 输出下对比 Triton 实现与 PyTorch `FP32` 参考解（容差 `atol=1e-3, rtol=1e-3`）；当 cuBLAS 可用且格式为 `mxfp8` 或 `nvfp4` 时，同步校验 cuBLASLt 的数值精度。

`bench_block_scaled` 固定 $M = 8192, N = 8192$ 并在指定 $K$ 值下预热 10 次后开启 `proton.activate()` 记录 Triton 与 cuBLASLt 的吞吐量（`tflop/s`）与耗时（`time/ms`），最终通过 `show_profile` 解析 `.hatchet` 性能树并打印报告。

```python
def validate_block_scaled(M, N, K, block_scale_type="nvfp4", clc=False):
    results = initialize_block_scaled(M, N, K, block_scale_type, compute_reference=True)
    a_desc, a_scale_desc, b_desc, b_scale_desc, rep_m, rep_n, rep_k, configs, reference = results[:9]
    a, b, a_scale_cublas, b_scale_cublas = results[9:]

    # Test Triton implementation
    output = block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, torch.float16, M, N, K, rep_m, rep_n,
                                 rep_k, configs, clc=clc)
    torch.testing.assert_close(reference, output.to(torch.float32), atol=1e-3, rtol=1e-3)

    # Test cuBLAS implementation if available (available for mxfp8 and nvfp4 only as of 13.1)
    if cublas and block_scale_type in ["mxfp8", "nvfp4"]:
        cublas_output = cublas_block_scaled_matmul(a, a_scale_cublas, b, b_scale_cublas,
                                                   block_scale_type=block_scale_type)
        torch.testing.assert_close(reference, cublas_output.to(torch.float32), atol=1e-3, rtol=1e-3)
        print(f"✅ (pass {block_scale_type} - Triton and cuBLAS)")
    else:
        print(f"✅ (pass {block_scale_type} - Triton only)")


def bench_block_scaled(K, block_scale_type="nvfp4", reps=10, warmup_reps=10, clc=False):
    assert K % 128 == 0
    M = 8192
    N = 8192
    print(f"Problem Shape = {M}x{N}x{K}")

    results = initialize_block_scaled(M, N, K, block_scale_type, compute_reference=False)
    a_desc, a_scale_desc, b_desc, b_scale_desc, rep_m, rep_n, rep_k, configs, _ = results[:9]
    a, b, a_scale_cublas, b_scale_cublas = results[9:]

    # Warmup
    for _ in range(warmup_reps):
        _ = block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, torch.float16, M, N, K, rep_m, rep_n, rep_k,
                                configs, clc=clc)
        if cublas is not None and supports_block_scaling() and block_scale_type in ["mxfp8", "nvfp4"]:
            _ = cublas_block_scaled_matmul(a, a_scale_cublas, b, b_scale_cublas, block_scale_type=block_scale_type)

    # Benchmark
    proton.activate()
    for _ in range(reps):
        _ = block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, torch.float16, M, N, K, rep_m, rep_n, rep_k,
                                configs, clc=clc)
        if cublas is not None and supports_block_scaling() and block_scale_type in ["mxfp8", "nvfp4"]:
            bytes_per_elem = a.element_size()
            # For nvfp4, K is in elements but a.shape[1] is in bytes, so use K/2 for byte calculation
            K_bytes = K if block_scale_type == "mxfp8" else K // 2
            with proton.scope(f"cublas [M={M}, N={N}, K={K}]",
                              {"bytes": bytes_per_elem * (M * K_bytes + N * K_bytes + M * N), "flops": 2. * M * N * K}):
                _ = cublas_block_scaled_matmul(a, a_scale_cublas, b, b_scale_cublas, block_scale_type=block_scale_type)
    proton.deactivate()
    print("Done benchmarking")


def show_profile(profile_name):
    import triton.profiler.viewer as proton_viewer

    metric_names = ["time/ms"]
    metric_names = ["tflop/s"] + metric_names
    file_name = f"{profile_name}.hatchet"
    tree, metrics = proton_viewer.parse(metric_names, file_name)
    proton_viewer.print_tree(tree, metrics)
```

---

## AMD CDNA4 (`gfx950`) MXFP4 内核与预重排实现

针对 AMD CDNA4 架构，`block_scaled_matmul_kernel_cdna4` 采用常规指针算术加载与 `tl.dot_scaled(..., "e2m1", ..., "e2m1")`，并依据编译期常量 `mfma_nonkdim`（`16` 或 `32`，通过 `matrix_instr_nonkdim` 传递给编译器）选择对应的缩放因子反重排 `reshape + permute` 链路，以精确逆转主机端 `shuffle_scales_cdna4` 所做的预打包变换：

- `mfma_nonkdim == 32`：主机端将 `(sm, sn)` 视图拆为 `(sm//32, 32, sn//8, 4, 2, 1)` 并 `permute(0, 2, 4, 1, 3, 5)` 后展平为 `(sm//32, sn*32)`；核函数内执行逆置换 `.reshape(..., 2, 32, 4, 1).permute(0, 3, 1, 4, 2, 5)`。
- `mfma_nonkdim == 16`：主机端将 `(sm, sn)` 视图拆为 `(sm//32, 2, 16, sn//8, 2, 4, 1)` 并 `permute(0, 3, 5, 2, 4, 1, 6)` 后展平为 `(sm//32, sn*32)`；核函数内执行逆置换 `.reshape(..., 4, 16, 2, 2, 1).permute(0, 5, 3, 1, 4, 2, 6)`。
- 输出写回使用 `cache_modifier=".wt"`（Write-Through 写穿透缓存策略），避免输出矩阵 $C$ 污染 L2 缓存中仍在复用的操作数块。

```python
@triton.jit
def block_scaled_matmul_kernel_cdna4(a_ptr, b_ptr, c_ptr, a_scales_ptr, b_scales_ptr, M, N, K, stride_am, stride_ak,
                                     stride_bk, stride_bn, stride_ck, stride_cm, stride_cn, stride_asm, stride_ask,
                                     stride_bsn, stride_bsk,
                                     # Meta-parameters
                                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                                     mfma_nonkdim: tl.constexpr):
    """Kernel for computing the matmul C = A x B.
    A and B inputs are in the microscale fp4 (mxfp4) format.
    A_scales and B_scales are in e8m0 format.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """

    pid = tl.program_id(axis=0)

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    # We assume 32 elements along K share the same scale.
    SCALE_GROUP_SIZE: tl.constexpr = 32
    num_k_iter = tl.cdiv(K, BLOCK_K // 2)
    # Create pointers for first block of A and B input matrices
    # The BLOCK sizes are of the elements and in fp4 we pack 2 per uint8 container.
    offs_k = tl.arange(0, BLOCK_K // 2)
    offs_k_split = offs_k
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # Create pointers for the first block of A and B scales
    offs_asn = (pid_n * (BLOCK_N // 32) + tl.arange(0, (BLOCK_N // 32))) % N
    offs_ks = tl.arange(0, BLOCK_K // SCALE_GROUP_SIZE * 32)

    # B scales are N x K even though B operand is K x N.
    b_scale_ptrs = (b_scales_ptr + offs_asn[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk)
    offs_asm = (pid_m * (BLOCK_M // 32) + tl.arange(0, (BLOCK_M // 32))) % M
    a_scale_ptrs = (a_scales_ptr + offs_asm[:, None] * stride_asm + offs_ks[None, :] * stride_ask)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, num_k_iter):
        # Here we "undo" the shuffle done in global memory (shuffle_scales_cdna4 function).
        if mfma_nonkdim == 32:
            a_scales = tl.load(a_scale_ptrs).reshape(BLOCK_M // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 2, 32, 4,
                                                     1).permute(0, 3, 1, 4, 2,
                                                                5).reshape(BLOCK_M, BLOCK_K // SCALE_GROUP_SIZE)
            b_scales = tl.load(b_scale_ptrs).reshape(BLOCK_N // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 2, 32, 4,
                                                     1).permute(0, 3, 1, 4, 2,
                                                                5).reshape(BLOCK_N, BLOCK_K // SCALE_GROUP_SIZE)
        elif mfma_nonkdim == 16:
            a_scales = tl.load(a_scale_ptrs).reshape(BLOCK_M // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 4, 16, 2, 2,
                                                     1).permute(0, 5, 3, 1, 4, 2,
                                                                6).reshape(BLOCK_M, BLOCK_K // SCALE_GROUP_SIZE)
            b_scales = tl.load(b_scale_ptrs).reshape(BLOCK_N // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 4, 16, 2, 2,
                                                     1).permute(0, 5, 3, 1, 4, 2,
                                                                6).reshape(BLOCK_N, BLOCK_K // SCALE_GROUP_SIZE)

        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs, cache_modifier=None)

        accumulator += tl.dot_scaled(a, a_scales, "e2m1", b, b_scales, "e2m1")

        # Advance the ptrs to the next K block.
        a_ptrs += (BLOCK_K // 2) * stride_ak
        b_ptrs += (BLOCK_K // 2) * stride_bk

        a_scale_ptrs += BLOCK_K * stride_ask
        b_scale_ptrs += BLOCK_K * stride_bsk

    c = accumulator.to(c_ptr.type.element_ty)

    # Write back the block of the output matrix C with masks.
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    c_ptrs = (c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :])
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

    tl.store(c_ptrs, c, mask=c_mask, cache_modifier=".wt")


def shuffle_scales_cdna4(scales: torch.Tensor, mfma_nonkdim: int):
    scales_shuffled = scales.clone()
    sm, sn = scales_shuffled.shape

    if mfma_nonkdim == 32:
        scales_shuffled = scales_shuffled.view(sm // 32, 32, sn // 8, 4, 2, 1)
        scales_shuffled = scales_shuffled.permute(0, 2, 4, 1, 3, 5).contiguous()
    elif mfma_nonkdim == 16:
        scales_shuffled = scales_shuffled.view(sm // 32, 2, 16, sn // 8, 2, 4, 1)
        scales_shuffled = scales_shuffled.permute(0, 3, 5, 2, 4, 1, 6).contiguous()

    scales_shuffled = scales_shuffled.view(sm // 32, sn * 32)
    return scales_shuffled


def initialize_block_scaled_amd(M, N, K, mfma_nonkdim):

    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 256
    configs = {
        "BLOCK_M": BLOCK_M,
        "BLOCK_N": BLOCK_N,
        "BLOCK_K": BLOCK_K,
        "num_stages": 2,
        "num_warps": 8,
        "mfma_nonkdim": mfma_nonkdim,
    }

    torch.manual_seed(5)

    x = MXFP4Tensor(size=(M, K), device="cuda").random()
    w = MXFP4Tensor(size=(N, K), device="cuda").random()

    x_scales = torch.randint(124, 128, (K // 32, M), dtype=torch.uint8, device="cuda")
    w_scales = torch.randint(124, 128, (K // 32, N), dtype=torch.uint8, device="cuda")
    x_scales = x_scales.T
    w_scales = w_scales.T
    x_scales_shuffled = shuffle_scales_cdna4(x_scales, configs["mfma_nonkdim"])
    w_scales_shuffled = shuffle_scales_cdna4(w_scales, configs["mfma_nonkdim"])

    return (
        x,
        w,
        x_scales,
        w_scales,
        x_scales_shuffled,
        w_scales_shuffled,
        configs,
    )


def validate_block_scaled_amd(M, N, K, block_scale_type="mxfp4", mfma_nonkdim=16):

    def run_torch(x, w, x_scales, w_scales, dtype):
        # First convert the x and w inputs to f32.
        x_f32 = x.to(torch.float32)
        w_f32 = w.to(torch.float32)
        # Next convert the e8m0 scales to f32.
        x_scales_f32 = fp8e8m0_to_float32(x_scales).repeat_interleave(32, dim=1)
        x_f32 = x_f32 * x_scales_f32
        w_scales_f32 = fp8e8m0_to_float32(w_scales).repeat_interleave(32, dim=1)
        w_f32 = w_f32 * w_scales_f32
        return torch.mm(x_f32, w_f32.T).to(dtype)

    x_mxfp4, w_mxfp4, x_scales, w_scales, x_scales_triton, w_scales_triton, configs = \
    initialize_block_scaled_amd(M, N, K, mfma_nonkdim)

    x = x_mxfp4.to_packed_tensor(dim=1)
    w = w_mxfp4.to_packed_tensor(dim=1)

    triton_out = torch.empty((M, N), device=x.device)
    triton_out = block_scaled_matmul_amd(x, w, x_scales_triton, w_scales_triton, configs)
    triton_out = triton_out.to(torch.float32)

    torch_out = run_torch(x_mxfp4, w_mxfp4, x_scales, w_scales, torch.float32)
    torch.testing.assert_close(torch_out, triton_out)
    print(f"✅ (pass {block_scale_type}, mfma_nonk_dim {mfma_nonkdim})")


def block_scaled_matmul_amd(x, w, x_scales_triton, w_scales_triton, configs):
    M, K = x.shape
    N, K = w.shape
    w = w.T
    triton_out = torch.empty((M, N), device=x.device)

    kernel_kwargs = {}
    kernel_kwargs["matrix_instr_nonkdim"] = configs["mfma_nonkdim"]

    BLOCK_M = configs["BLOCK_M"]
    BLOCK_N = configs["BLOCK_N"]

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)

    triton_out = torch.empty((M, N), device="cuda")

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    block_scaled_matmul_kernel_cdna4[grid](x, w, triton_out, x_scales_triton, w_scales_triton, M, N, K, x.stride(0),
                                           x.stride(1), w.stride(0), w.stride(1), 0, triton_out.stride(0),
                                           triton_out.stride(1), x_scales_triton.stride(0), x_scales_triton.stride(1),
                                           w_scales_triton.stride(0), w_scales_triton.stride(1), BLOCK_M, BLOCK_N,
                                           configs["BLOCK_K"], configs["mfma_nonkdim"], num_warps=configs["num_warps"],
                                           num_stages=configs["num_stages"], **kernel_kwargs)
    triton_out = triton_out.to(torch.float32)

    return triton_out


def bench_block_scaled_amd(K, block_scale_type="mxfp4", reps=10, mfma_nonkdim=16):
    assert K % 128 == 0
    M = 8192
    N = 8192
    print(f"Problem Shape = {M}x{N}x{K}")

    x_mxfp4, w_mxfp4, x_scales, w_scales, x_scales_triton, w_scales_triton, configs = \
    initialize_block_scaled_amd(M, N, K, mfma_nonkdim)

    x = x_mxfp4.to_packed_tensor(dim=1)
    w = w_mxfp4.to_packed_tensor(dim=1)

    proton.activate()
    for _ in range(reps):
        _ = block_scaled_matmul_amd(x, w, x_scales_triton, w_scales_triton, configs)
    proton.deactivate()
    print("Done benchmarking")
```

---

## 主程序入口与命令行参数解析

脚本入口解析 `-K`、`--K_range`、`--K_step`、`--bench`、`--format`（支持 `mxfp4`、`nvfp4`、`mxfp8`、`mixed`）及 `--clc`（仅限 NVIDIA SM100+）。运行流程依次执行：

1. 校验硬件是否支持块缩放矩阵乘法，以及 `--clc` 是否在 SM100+ 上调用；
2. 在 $8192 \times 8192 \times 8192$ 规模上执行正确性测试（AMD 端依次测试 `mfma_nonkdim=16` 与 `mfma_nonkdim=32`）；
3. 若启用 `--bench`，启动 `proton.start("block_scaled_matmul", hook="triton")` 对 `K_range` 内每个维度执行 10000 次迭代并输出 `.hatchet` 性能摘要。

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-K", type=int, required=False, default=512)
    parser.add_argument("--K_range", type=int, nargs=2)
    parser.add_argument("--K_step", type=int, default=512)
    parser.add_argument("--bench", action="store_true", default=True)
    parser.add_argument("--format", type=str, choices=["mxfp4", "nvfp4", "mxfp8", "mixed"], default="nvfp4")
    parser.add_argument("--clc", action="store_true", help="Enable CLC scheduling on NVIDIA SM100+")
    args = parser.parse_args()

    if args.clc and (not is_cuda() or torch.cuda.get_device_capability()[0] < 10):
        parser.error("--clc requires an NVIDIA SM100+ GPU")

    if not supports_block_scaling():
        print("⛔ This example requires GPU support for block scaled matmul")
    else:
        if args.K and args.K_range is None:
            args.K_range = [args.K, args.K]
            args.K_step = 1  # doesn't matter as long as it's not 0

        torch.manual_seed(42)

        if is_cuda():
            validate_block_scaled(8192, 8192, 8192, block_scale_type=args.format, clc=args.clc)
        elif is_hip_cdna4():
            assert args.format == "mxfp4", "AMD tutorial only supports mxpf4 format currently"
            validate_block_scaled_amd(8192, 8192, 8192, block_scale_type=args.format, mfma_nonkdim=16)
            validate_block_scaled_amd(8192, 8192, 8192, block_scale_type=args.format, mfma_nonkdim=32)

        if args.bench:
            proton.start("block_scaled_matmul", hook="triton")
            proton.deactivate()  # Skip argument creation
            for K in range(args.K_range[0], args.K_range[1] + 1, args.K_step):
                if is_cuda():
                    bench_block_scaled(K, reps=10000, block_scale_type=args.format, clc=args.clc)
                elif is_hip_cdna4():
                    bench_block_scaled_amd(K, reps=10000, block_scale_type=args.format, mfma_nonkdim=16)
                    bench_block_scaled_amd(K, reps=10000, block_scale_type=args.format, mfma_nonkdim=32)
            proton.finalize()
            show_profile("block_scaled_matmul")
```
