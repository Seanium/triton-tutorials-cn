本篇为 Gluon 官方教程 `11-tcgen05-mma-scaled.py` 的完整中文精译与源码逐段解析版。本教程面向 NVIDIA Blackwell（Compute Capability 10）第五代张量核，从零开始系统演示如何利用底层原语 `tcgen05_mma_scaled` 与 `tcgen05_copy` 编写高性能块缩放矩阵乘法（Block-Scaled GEMM）：涵盖 `MXFP8`、`MXFP4`、`NVFP4` 以及 `MXFP8 × MXFP4` 混合精度格式，依次经历**朴素行主序缩放加载（33–70 TFLOPS）→ 全局内存块连续重排（20× 提速至 1435 TFLOPS）→ 5D 打包块布局与 TMA 加载（2081 TFLOPS）→ 共享内存零寄存器 `tcgen05_copy` 异步搬运（2147 TFLOPS）→ 持久化软件流水线与 Warp 特化流水线（4871 TFLOPS，逼近 5 PFLOPS 硬件峰值）**的完整演进路径，并完整保留官方全部 1551 行可执行源码。

---

## 概述：块缩放矩阵乘法与 `tcgen05_mma_scaled`

**块缩放（Block Scaling）**是一种量化技术，它将浮点张量 $X$ 量化为两个张量：与原张量形状相同但采用更低精度数据类型的量化张量 $Q$，以及缩放因子张量（Scale Tensor）$S$。张量 $X$ 通过被划分为等大小的分块（Block）来量化为 $Q$，其中每个分块关联一个单独的缩放因子。

在对块缩放张量执行矩阵乘法时，我们需要将量化操作数及其缩放因子同时从全局内存加载到 SM 上，并通过将每个量化数值块乘以其对应的缩放因子来进行反量化（Dequantization），随后再以更高精度执行矩阵乘加（MMA）运算。

尽管我们可以先反量化再用常规张量核指令（如 `tcgen05_mma`）加速 MMA，但 **NVIDIA Blackwell GPU** 提供了针对块缩放 MMA 的原生硬件加速，即 **`tcgen05_mma_scaled`** 指令——它将操作数反量化与 MMA 融合进了单条硬件指令中。

`tcgen05_mma_scaled` 支持以下特定的块缩放量化方案：

- **`nvfp4`**：NVIDIA 专有的 FP4 量化方案，使用 `VEC_SIZE = 16` 以及 `float8_e4m3fn` 格式的缩放因子。
- **`mxfp4` / `mxfp6` / `mxfp8`**（注：官方原文此处误笔为 `mxfp4/mxfp6/mxfp6`，实际指代 OCP 标准的 `fp4/fp6/fp8`）：开放计算项目（Open Compute Project, OCP）定义的微缩放格式（Microscaling Format, MX），覆盖 `fp4` / `fp6` / `fp8`，使用 `VEC_SIZE = 32` 以及 `fp8e8m0` 格式的缩放因子。

Gluon 目前不支持 `mxfp6`，因为 Gluon 尚未暴露 `fp6` 数据类型。MX 缩放因子采用 **`e8m0`** 格式，即 0 位尾数（Mantissa）和 8 位指数（Exponent）；换言之，它们表示从 $2^{-127}$ 到 $2^{127}$ 的 2 的幂次，而编码值 `255` 表示 `NaN`。

`nvfp4`、`mxfp4` 与 `mxfp8` 量化方案均使用长度为 `VEC_SIZE` 的 1D 分块，并沿着 MMA 的归约维度（即 **$K$ 维度**）对原始张量进行量化。例如，对于如下形式的块缩放 MMA：

$$
C = (A \cdot A_{\text{scale}}) \,@\, (B \cdot B_{\text{scale}})
$$

各张量具有如下形状：

```text
A.shape = (M, K)
B.shape = (N, K)
A_scale.shape = (M, K // VEC_SIZE)
B_scale.shape = (N, K // VEC_SIZE)
```

每个缩放因子都会沿 $K$ 维度广播，并与 $A$、$B$ 张量中连续的 `VEC_SIZE` 个元素向量相乘。

Gluon 当前对于 `tcgen05_mma_scaled` **仅支持转置形式的 $B$ 操作数**，这意味着它要求 $B$ 分块在共享内存中的形状为 `[BLOCK_N, BLOCK_K]`，并在传入 `tcgen05_mma_scaled` 时将其作为转置共享内存描述符（`b_smem.permute((1, 0))`）馈入。

在本教程中，我们将首先演示如何使用 `tcgen05_mma_scaled` 执行硬件加速的块缩放 MMA；接着介绍如何利用 `tcgen05_copy` 将缩放因子高效拷贝至张量内存（Tensor Memory, TMEM）；随后探讨如何在全局内存中为缩放因子选择高效布局；最后展示如何编写软件流水线化（Pipelined）与 Warp 特化（Warp-Specialized）的高性能块缩放 GEMM 内核。

---

## 环境准备与前置模块导入

本教程依赖 Blackwell 架构（Compute Capability 10）GPU，并直接复用了 Gluon 教程 07（持久化调度 `07-persistence`）与教程 08（Warp 特化计数器 `08-warp-specialization`）中的工具组件。

```python
import itertools
import importlib
import pytest
import triton
import torch
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
from dataclasses import replace
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    TensorMemoryScalesLayout,
    allocate_tensor_memory,
    fence_async_shared,
    tensor_memory_descriptor,
    tcgen05_copy,
    tcgen05_commit,
    tcgen05_mma_scaled,
    mbarrier,
    tma,
)


def is_blackwell():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] == 10


if __name__ == "__main__" and not is_blackwell():
    raise RuntimeError("This tutorial requires a Blackwell NVIDIA GPU")

# Re-use utilities from the previous tutorials.
t7 = importlib.import_module("07-persistence")
t8 = importlib.import_module("08-warp-specialization")
```

---

## 一、基础块缩放矩阵乘法内核（`simple_mma_scaled`）

我们先编写一个最简单的块缩放矩阵乘法内核。首先假设缩放因子采用与其对应数据块一致的常规 2D 行主序布局。具体来说，$A$、$B$、$A_{\text{scale}}$、$B_{\text{scale}}$ 四个张量具有如下形状：

```text
A.shape = (M, K)
B.shape = (N, K)
A_scale.shape = (M, K // VEC_SIZE)
B_scale.shape = (N, K // VEC_SIZE)
```

需要注意，Gluon 通过将 **2 个 `fp4` 元素打包进 1 个 `uint8` 元素**的方式来表示 `fp4` 数据类型。通常我们沿归约维度（即 $K$ 维度）对 `fp4` 元素进行打包。例如，如果 $A$ 和 $B$ 均为沿 $K$ 维打包为 `uint8` 的 `fp4e2m1` 张量，它们的物理存储形状则为：

```text
A.shape = (M, K // 2)
B.shape = (N, K // 2)
A_scale.shape = (M, K // VEC_SIZE)
B_scale.shape = (N, K // VEC_SIZE)
```

在基础内核 `simple_mma_scaled_kernel` 中：

1. **操作数与子字节换算**：通过判断 `a_desc.dtype == gl.uint8` 确定是否为 FP4，将 `A_ELEM_PER_BYTE` 设为 `2` 或 `1`，从而将逻辑步长 `BLOCK_K` 与偏移 `k` 准确换算为 `uint8` 坐标 `off_k_a = k // A_ELEM_PER_BYTE`。
2. **张量内存（TMEM）双区分配**：
   - 缩放因子使用专属布局 `TensorMemoryScalesLayout()` 分配在 TMEM 中（注意 `b_scale_tmem` 的形状始终为 `[BLOCK_N, BLOCK_K // VEC_SIZE]`）；
   - FP32 累加器使用 `TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)` 分配在 TMEM 中。
3. **缩放因子路径**：在每次 $K$ 循环迭代中，通过 `gl.load` 将缩放因子加载到寄存器，再调用 `gl.convert_layout` 转换为 `tmem.get_reg_layout()`，然后通过 `store()` 写入 TMEM。
4. **混合精度与硬件约束**：
   - 当一个操作数是 `mxfp8` 而另一个是 `mxfp4` 时，FP4 操作数在共享内存中必须开启填充（`fp4_padded=True`），且 TMA 描述符要求 128 字节 Swizzle 宽度，因此沿连续维的块大小至少为 64 字节（对应 `BLOCK_K >= 128`）；
   - `TensorMemoryScalesLayout` 写入 TMEM 要求至少 32 行，故 `BLOCK_N >= 32`；使用 `tcgen05_mma_scaled` 要求 `BLOCK_M == 128`；且 `BLOCK_K >= VEC_SIZE`。
   - 循环结束后必须对所有 `mbarrier` 调用 `mbarrier.invalidate()`，避免后续在共享内存中分配 `acc_smem` 复用同一段地址时触发未定义行为（UB）或内存损坏。

```python
@gluon.jit
def simple_mma_scaled_kernel(a_desc, b_desc, c_desc, a_scale_ptr, a_scale_stride_m, a_scale_stride_k, b_scale_ptr,
                             b_scale_stride_n, b_scale_stride_k, VEC_SIZE: gl.constexpr):
    # If the operand dtype is fp4, they will be packed into uint8.
    A_IS_FP4: gl.constexpr = a_desc.dtype == gl.uint8
    B_IS_FP4: gl.constexpr = b_desc.dtype == gl.uint8
    # fp4 is a sub-byte dtype, so we need to account for this when loading the
    # operands from a uint8 tensor descriptor.
    A_ELEM_PER_BYTE: gl.constexpr = 2 if A_IS_FP4 else 1
    B_ELEM_PER_BYTE: gl.constexpr = 2 if B_IS_FP4 else 1

    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    # BLOCK_K represents the number of actual elements along K.
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    K = a_desc.shape[1] * A_ELEM_PER_BYTE

    # Allocate shared memory for the operands.
    a_smem = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_type.shape, b_desc.layout)

    # Allocate tensor memory for the scales. The scales must have the layout
    # `TensorMemoryScalesLayout`. Note that the B scales are always passed to
    # `tcgen05_mma_scaled` as [BLOCK_N, BLOCK_K // VEC_SIZE].
    scale_layout: gl.constexpr = TensorMemoryScalesLayout()
    a_scale_tmem = allocate_tensor_memory(a_scale_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K // VEC_SIZE], scale_layout)
    b_scale_tmem = allocate_tensor_memory(b_scale_ptr.dtype.element_ty, [BLOCK_N, BLOCK_K // VEC_SIZE], scale_layout)

    # Allocate tensor memory for the accumulator.
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)
    use_acc = False

    # Allocate a barrier to track the operand loads and MMA.
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.init(mma_bar, count=1)
    phase = 0

    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    for k in range(0, K, BLOCK_K):
        # BLOCK_K is the number of logical elements along K to load in a tile.
        # For sub-byte dtypes like fp4, translate them into uint8 offset.
        off_k_a = k // A_ELEM_PER_BYTE
        off_k_b = k // B_ELEM_PER_BYTE

        # Load the A and B tiles.
        mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, off_k_a], bar, a_smem)
        tma.async_load(b_desc, [off_n, off_k_b], bar, b_smem)
        mbarrier.wait(bar, phase)

        # Load the scales. We must always feed `b_scales` into `tcgen05_mma_scaled`
        # as [BLOCK_N, BLOCK_K // VEC_SIZE].
        coalesced_2d_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, gl.num_warps()], [1, 0])

        # Compute the right offsets by dividing the offset along K by VEC_SIZE.
        a_scale_offs_m = off_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, coalesced_2d_layout))
        a_scale_offs_k = k // VEC_SIZE + gl.arange(0, BLOCK_K // VEC_SIZE, layout=gl.SliceLayout(
            0, coalesced_2d_layout))
        a_scale = gl.load(a_scale_ptr + a_scale_offs_m[:, None] * a_scale_stride_m +
                          a_scale_offs_k[None, :] * a_scale_stride_k)

        b_scale_offs_n = off_n + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, coalesced_2d_layout))
        b_scale_offs_k = k // VEC_SIZE + gl.arange(0, BLOCK_K // VEC_SIZE, layout=gl.SliceLayout(
            0, coalesced_2d_layout))
        b_scale = gl.load(b_scale_ptr + b_scale_offs_n[:, None] * b_scale_stride_n +
                          b_scale_offs_k[None, :] * b_scale_stride_k)

        # We have to write the scales to tensor memory. Convert them into a the right
        # layout so we can write into tensor memory with layout `TensorMemoryScalesLayout`.
        a_scale_layout: gl.constexpr = a_scale_tmem.get_reg_layout()
        b_scale_layout: gl.constexpr = b_scale_tmem.get_reg_layout()
        a_scale = gl.convert_layout(a_scale, a_scale_layout)
        b_scale = gl.convert_layout(b_scale, b_scale_layout)
        a_scale_tmem.store(a_scale)
        b_scale_tmem.store(b_scale)

        # Pass the operand and scale tensors to `tcgen05_mma_scaled` along with the right
        # operand format strings.
        a_format: gl.constexpr = "e2m1" if A_IS_FP4 else "e4m3"
        b_format: gl.constexpr = "e2m1" if B_IS_FP4 else "e4m3"
        # Pass the operand and scale tensors to `tcgen05_mma_scaled` along with the right
        # operand format strings. Accumulate in-place with `use_acc`, which is set to False
        # on the first iteration to zero-initialize the accumulator. The B operand must be
        # transposed in shared memory.
        tcgen05_mma_scaled(a_smem, b_smem.permute((1, 0)), acc_tmem, a_scale_tmem, b_scale_tmem, a_format, b_format,
                           use_acc=use_acc)
        # Commit the MMA and wait for it to complete.
        tcgen05_commit(mma_bar)
        mbarrier.wait(mma_bar, phase)
        use_acc = True
        phase ^= 1

    # Make sure to invalidate the barriers after we are done with them to avoid
    # race conditions and memory corruption errors. This is especially important
    # because a few lines below we are allocating shared memory for the async TMA
    # store of the accumulator. Re-using mbarrier shared memory without calling
    # `invalidate` is undefined behaviour.
    mbarrier.invalidate(bar)
    mbarrier.invalidate(mma_bar)

    # Load the accumulator tile from tensor memory and convert it to the output dtype.
    acc = acc_tmem.load()
    acc = acc.to(c_desc.dtype)

    # Write the accumulator via TMA store.
    acc_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)
    acc_smem.store(acc)
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], acc_smem)
    tma.store_wait(0, deps=[acc_smem])


def make_operand_descriptor(value: torch.Tensor, BLOCK_MN: int, BLOCK_K: int, MIXED_PREC: bool):
    # If the operand dtype is fp4, they will be packed into uint8.
    IS_FP4 = value.dtype == torch.uint8
    ELEM_PER_BYTE = 2 if IS_FP4 else 1

    # When performing a mixed-precision `tcgen05_mma_scaled`, where one operand
    # is mxfp8 and the other is mxfp4, the fp4 operand is padded in shared memory.
    IS_MIXED_PREC_FP4 = MIXED_PREC and IS_FP4
    layout = gl.NVMMASharedLayout.get_default_for(
        [BLOCK_MN, BLOCK_K // ELEM_PER_BYTE],
        gl.uint8 if IS_FP4 else gl.float8e4nv,
        fp4_padded=IS_MIXED_PREC_FP4,
    )
    return TensorDescriptor.from_tensor(value, [BLOCK_MN, BLOCK_K // ELEM_PER_BYTE], layout)


def make_output_descriptor(M: int, N: int, dtype: torch.dtype, BLOCK_M: int, BLOCK_N: int):
    C = torch.empty(M, N, device="cuda", dtype=dtype)
    C_dtype = getattr(gl, str(dtype).split('.')[1])
    C_desc_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], C_dtype)
    return TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], C_desc_layout)


def simple_mma_scaled(A, B, A_scale, B_scale, VEC_SIZE, out_dtype=torch.float16, BLOCK_M=128, BLOCK_N=128, BLOCK_K=128):
    M, N = A.shape[0], B.shape[0]

    is_nvfp4 = A_scale.dtype == torch.float8_e4m3fn
    assert not is_nvfp4 or B_scale.dtype == A_scale.dtype, "tcgen05_mma_scaled does not support mixing nvfp4 with other microscaled formats"
    # Our MMA block size must be at least the size of the scale vector.
    assert BLOCK_K >= VEC_SIZE, f"{BLOCK_K=} must be at least the size of the scale vector {VEC_SIZE=}"
    # TensorMemoryScalesLayout requires at least 32 rows when writing to tensor
    # memory. The A scales will have 128 rows because BLOCK_M must be 128 to use
    # `tcgen05_mma_scaled`, but BLOCK_N will cannot be less than 32.
    assert BLOCK_N >= 32, f"{BLOCK_N=} must be at least 32"
    assert BLOCK_M == 128, f"{BLOCK_M=} must be 128"

    # Mixed precision is when one operand is mxfp4 and the other is mxfp8.
    MIXED_PREC = A.dtype != B.dtype

    # TMA tensor descriptors require the swizzling byte width to be 128 for fp4
    # padded operands. In practice this means the TMA tensor descriptor block
    # shape along the contiguous dimension must be at least 64.
    #
    # In other words, if we have mixed precision, BLOCK_K must be at least 128
    # for the fp4 TMA descriptor's inner dimension to be at least 64.
    assert not MIXED_PREC or BLOCK_K >= 128, f"{BLOCK_K=} must be at least 128 for mixed precision fp4 operands"

    A_desc = make_operand_descriptor(A, BLOCK_M, BLOCK_K, MIXED_PREC)
    B_desc = make_operand_descriptor(B, BLOCK_N, BLOCK_K, MIXED_PREC)
    C_desc = make_output_descriptor(M, N, out_dtype, BLOCK_M, BLOCK_N)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    simple_mma_scaled_kernel[grid](A_desc, B_desc, C_desc, A_scale, *A_scale.stride(), B_scale, *B_scale.stride(),
                                   VEC_SIZE)
    return C_desc.base
```

### 量化张量构造工具与正确性测试

我们可以使用 `triton.tools.mxfp` 中的通用工具来管理量化张量：`MXFP4Tensor` 封装了子字节 `fp4` 元素张量，而 `MXScaleTensor` 封装了由 `e8m0` 格式 MX 缩放因子组成的 `uint8` 张量。

```python
def random_quantized_tensor(MN, K, format):
    assert format in ["mxfp4", "mxfp8", "nvfp4"]
    VEC_SIZE = 16 if format == "nvfp4" else 32

    # Generate a random quantized tensor and its scale factors, assuming we are
    # scaling along the K dimension.
    base = MXFP4Tensor(size=(MN, K), device="cuda").random()
    scale = MXScaleTensor(size=(MN, K // VEC_SIZE), device="cuda").random(low=1 / 128, high=2.0)

    # Compute the dequantized tensor to use for testing.
    ref = base.to(torch.float32)
    scale_ref = scale.to(torch.float32)
    value = ref * scale_ref.repeat_interleave(VEC_SIZE, dim=1)

    if format == "mxfp8":
        # For mxfp8, convert the tensor to a regular float8 torch tensor.
        return ref.to(torch.float8_e4m3fn), scale.data, value
    elif format == "mxfp4":
        # For mxfp4, pack the elements along the K dimension.
        return base.to_packed_tensor(dim=1), scale.data, value
    else:
        # For nvfp4, pack the elements along the K dimension, and convert the
        # scale factors to float8_e4m3fn.
        return base.to_packed_tensor(dim=1), scale_ref.to(torch.float8_e4m3fn), value


@pytest.mark.parametrize("M, N, K", [(2048, 2048, 4096)])
@pytest.mark.parametrize("BLOCK_N", [32, 64, 128, 256])
@pytest.mark.parametrize("BLOCK_K", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("a_format, b_format",
                         list(itertools.product(["mxfp8", "mxfp4"], repeat=2)) + [("nvfp4", "nvfp4")])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_simple_mma_scaled(M, N, K, a_format, b_format, BLOCK_N, BLOCK_K):
    if a_format in ["mxfp4", "nvfp4"] and b_format in ["mxfp4", "nvfp4"] and BLOCK_K <= 32:
        pytest.skip("BLOCK_K must be greater than 32 for fp4 formats")
    if a_format != b_format and BLOCK_K < 128:
        pytest.skip("BLOCK_K must be at least 128 for mixed precision operands")
    torch.manual_seed(0)
    A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
    B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
    C_ref = A_ref @ B_ref.T
    C = simple_mma_scaled(A, B, A_scale, B_scale, VEC_SIZE=16 if a_format == "nvfp4" else 32, BLOCK_N=BLOCK_N,
                          BLOCK_K=BLOCK_K)
    torch.testing.assert_close(C_ref, C.to(torch.float32), atol=1e-3, rtol=1e-3)
```

### 基础内核基准测试与 Nsight Compute 性能诊断

我们当然知道可以通过软件流水线（Software Pipelining）和/或 Warp 特化（Warp-Specialization）来提升基础块缩放矩阵乘法内核的性能。但在动手做流水线之前，还有几个关键方面可以大幅优化块缩放 GEMM——核心在于**优化 MMA 缩放因子的访存与布局处理方式**。

当前缩放因子沿内层维度（即 $K$ 维度）连续存储。然而，由于我们加载缩放因子时使用的块形状为 `[BLOCK_M, BLOCK_K // VEC_SIZE]`，即便 `BLOCK_K` 很大，沿连续维度的单行加载字节数依然远小于缓存行大小（128 字节）。例如，当 `BLOCK_K = 256` 且采用 MX 缩放（`VEC_SIZE = 32`）时，沿连续维度的加载长度仅为 **8 字节**。这会导致极低效的全局内存合并访存（Coalescing）、向量化失效以及极差的 L2 缓存利用率。

```python
if __name__ == "__main__":
    M, N, K = 8192, 8192, 8192
    BLOCK_N = 256
    formats = [("mxfp8", "mxfp8"), ("mxfp4", "mxfp4"), ("mxfp8", "mxfp4"), ("nvfp4", "nvfp4")]
    print(f"Benchmarking simple_mma_scaled ({M=}, {N=}, {K=})")
    print("===============================================================")
    print("|    format     |   tflops/s   |")
    print("|---------------|--------------|")
    for a_format, b_format in formats:
        A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
        B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
        # Use BLOCK_K=256 when both operands are fp4, otherwise use BLOCK_K=128.
        BLOCK_K = 256 if "fp4" in a_format and "fp4" in b_format else 128
        VEC_SIZE = 16 if a_format == "nvfp4" else 32

        ms = triton.testing.do_bench_cudagraph(
            lambda: simple_mma_scaled(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K))
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"| {a_format} x {b_format} | {tflops_per_sec:>8.2f}     |")
    print()
```

实测基准结果如下：

| 数据格式（`format`） | 实测算力（`tflops/s`） |
| :--- | :---: |
| `mxfp8 x mxfp8` | 33.41 |
| `mxfp4 x mxfp4` | 67.02 |
| `mxfp8 x mxfp4` | 34.60 |
| `nvfp4 x nvfp4` | 70.84 |

这个性能表现极其糟糕。不过，光看数字尚不清楚其中有多少性能损失是由缩放因子造成的。如果使用 Nsight Compute 对 `mxfp8 x mxfp8` 用例执行微基准剖析：

```bash
ncu --set full --kernel-name simple_mma_scaled_kernel
```

输出中将会出现如下告警信息：

```text
Section: Memory Workload Analysis Tables
OPT   Est. Speedup: 15.72%
      The memory access pattern for global loads from L1TEX might not be optimal. On average, only 4.0 of the 32
      bytes transmitted per sector are utilized by each thread. This could possibly be caused by a stride between
      threads. Check the Source Counters section for uncoalesced global loads.
----- --------------------------------------------------------------------------------------------------------------
OPT   Est. Speedup: 17.41%
      The memory access pattern for local loads from L1TEX might not be optimal. On average, only 1.0 of the 32
      bytes transmitted per sector are utilized by each thread. This could possibly be caused by a stride between
      threads. Check the Source Counters section for uncoalesced local loads.
----- --------------------------------------------------------------------------------------------------------------
OPT   Est. Speedup: 17.41%
      The memory access pattern for local stores to L1TEX might not be optimal. On average, only 1.0 of the 32
      bytes transmitted per sector are utilized by each thread. This could possibly be caused by a stride between
      threads. Check the Source Counters section for uncoalesced local stores.
```

剖析结果印证了我们的猜测：从全局内存加载缩放因子的效率非常低下（每个 32 字节 Sector 平均仅利用了 4.0 字节，同时伴随着严重的局部内存溢出与 1/32 字节利用率）。

---

## 二、全局内存块连续重排布局（`mma_scaled_contig`）

我们可以通过改变缩放因子在全局内存中的存储布局来解决上述问题，使得每个 `[BLOCK_M, BLOCK_K // VEC_SIZE]` 缩放子块在全局内存中是完全连续的。

一种直接的思路是将缩放张量排布为如下 4D 形状：

```text
[M // BLOCK_M, K // BLOCK_K, BLOCK_M, BLOCK_K // VEC_SIZE]
```

其内存序为 `order = [?, ?, 1, 0]`，即先沿 `dim = 3` 连续、再沿 `dim = 2` 连续。其中前两个维度分别对应 $M$ 轴与 $K$ 轴的网格分块索引，后两个维度则是单个 Program 在一次 $K$ 循环迭代中所需要的全部缩放因子。

具体实现方式是：将原张量按块尺寸拆分为 `[M // BLOCK_M, BLOCK_M, SCALE_K // SCALES_BLOCK_K, SCALES_BLOCK_K]`（注：原文注释中表述为 `(K // BLOCK_K) // (BLOCK_K // VEC_SIZE)`，代码实为 `SCALE_K // SCALES_BLOCK_K`，即 `K // BLOCK_K`），再按 `(0, 2, 1, 3)` 转置使块内维度位于末尾，并调用 `.contiguous()` 物化连续内存。

```python
def relayout_scales_contiguous(scales: torch.Tensor, BLOCK_MN: int, BLOCK_K: int, VEC_SIZE: int):
    MN, SCALE_K = scales.shape[0], scales.shape[1]
    SCALES_BLOCK_K = BLOCK_K // VEC_SIZE
    scales = scales.reshape(MN // BLOCK_MN, BLOCK_MN, SCALE_K // SCALES_BLOCK_K, SCALES_BLOCK_K)
    scales = scales.permute(0, 2, 1, 3)
    return scales.contiguous()
```

现在我们基于新的缩放因子布局重写内核。除缩放因子的加载部分改为完全合并的 1D 连续加载并 `reshape` 回 2D 外，其余部分与 `simple_mma_scaled_kernel` 完全一致：

```python
@gluon.jit
def mma_scaled_contig_kernel(a_desc, b_desc, c_desc, a_scale_ptr, b_scale_ptr, VEC_SIZE: gl.constexpr):
    # ======= Begin unchanged code from `simple_mma_scaled_kernel` =======
    A_IS_FP4: gl.constexpr = a_desc.dtype == gl.uint8
    B_IS_FP4: gl.constexpr = b_desc.dtype == gl.uint8
    A_ELEM_PER_BYTE: gl.constexpr = 2 if A_IS_FP4 else 1
    B_ELEM_PER_BYTE: gl.constexpr = 2 if B_IS_FP4 else 1
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    K = a_desc.shape[1] * A_ELEM_PER_BYTE

    a_smem = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_type.shape, b_desc.layout)

    scale_layout: gl.constexpr = TensorMemoryScalesLayout()
    a_scale_tmem = allocate_tensor_memory(a_scale_ptr.dtype.element_ty, [BLOCK_M, BLOCK_K // VEC_SIZE], scale_layout)
    b_scale_tmem = allocate_tensor_memory(b_scale_ptr.dtype.element_ty, [BLOCK_N, BLOCK_K // VEC_SIZE], scale_layout)
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)
    use_acc = False

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.init(mma_bar, count=1)
    phase = 0
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    for k in range(0, K, BLOCK_K):
        off_k_a = k // A_ELEM_PER_BYTE
        off_k_b = k // B_ELEM_PER_BYTE

        mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, off_k_a], bar, a_smem)
        tma.async_load(b_desc, [off_n, off_k_b], bar, b_smem)
        mbarrier.wait(bar, phase)

        # ======= End unchanged code from `simple_mma_scaled_kernel` =======

        SCALE_K = K // VEC_SIZE
        SCALE_BLOCK_K: gl.constexpr = BLOCK_K // VEC_SIZE
        # We know the global memory tensor `a_scale` is contiguous with shape
        # [M // BLOCK_M, SCALE_K // SCALE_BLOCK_K, BLOCK_M, SCALE_BLOCK_K]. Each inner
        # loop tile will load `a_scale[pid_m, k // BLOCK_K, :, :]`.
        a_stride_k: gl.constexpr = BLOCK_M * SCALE_BLOCK_K
        a_stride_m = SCALE_K // SCALE_BLOCK_K * a_stride_k
        b_stride_k: gl.constexpr = BLOCK_N * SCALE_BLOCK_K
        b_stride_n = SCALE_K // SCALE_BLOCK_K * b_stride_k

        # Load `a_scale[pid_m, k // BLOCK_K, :, :]`. Since we know the inner two
        # dimensions are contiguous, we can use a 1D load for simplicity.
        coalesced_1d: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])

        a_scale_base = a_scale_ptr + pid_m * a_stride_m + k // BLOCK_K * a_stride_k
        b_scale_base = b_scale_ptr + pid_n * b_stride_n + k // BLOCK_K * b_stride_k
        a_scale = gl.load(a_scale_base + gl.arange(0, BLOCK_M * SCALE_BLOCK_K, coalesced_1d))
        b_scale = gl.load(b_scale_base + gl.arange(0, BLOCK_N * SCALE_BLOCK_K, coalesced_1d))
        a_scale = a_scale.reshape(BLOCK_M, SCALE_BLOCK_K)
        b_scale = b_scale.reshape(BLOCK_N, SCALE_BLOCK_K)

        # ======= Begin unchanged code from `simple_mma_scaled_kernel` =======
        a_scale_layout: gl.constexpr = a_scale_tmem.get_reg_layout()
        b_scale_layout: gl.constexpr = b_scale_tmem.get_reg_layout()
        a_scale = gl.convert_layout(a_scale, a_scale_layout)
        b_scale = gl.convert_layout(b_scale, b_scale_layout)
        a_scale_tmem.store(a_scale)
        b_scale_tmem.store(b_scale)

        a_format: gl.constexpr = "e2m1" if A_IS_FP4 else "e4m3"
        b_format: gl.constexpr = "e2m1" if B_IS_FP4 else "e4m3"
        tcgen05_mma_scaled(a_smem, b_smem.permute((1, 0)), acc_tmem, a_scale_tmem, b_scale_tmem, a_format, b_format,
                           use_acc=use_acc)
        tcgen05_commit(mma_bar)
        mbarrier.wait(mma_bar, phase)
        use_acc = True
        phase ^= 1

    mbarrier.invalidate(bar)
    mbarrier.invalidate(mma_bar)
    acc = acc_tmem.load()
    acc = acc.to(c_desc.dtype)
    acc_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)
    acc_smem.store(acc)
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], acc_smem)
    tma.store_wait(0, deps=[acc_smem])
    # ======= End unchanged code from `simple_mma_scaled_kernel` =======


def mma_scaled_contig(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K, out_dtype=torch.float16):
    M, N = A.shape[0], B.shape[0]
    MIXED_PREC = A.dtype != B.dtype
    A_desc = make_operand_descriptor(A, BLOCK_M, BLOCK_K, MIXED_PREC)
    B_desc = make_operand_descriptor(B, BLOCK_N, BLOCK_K, MIXED_PREC)
    C_desc = make_output_descriptor(M, N, out_dtype, BLOCK_M, BLOCK_N)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    mma_scaled_contig_kernel[grid](A_desc, B_desc, C_desc, A_scale, B_scale, VEC_SIZE)
    return C_desc.base


@pytest.mark.parametrize("M, N, K", [(2048, 2048, 4096)])
@pytest.mark.parametrize("BLOCK_N", [32, 64, 128, 256])
@pytest.mark.parametrize("BLOCK_K", [32, 64, 128, 256, 512])
@pytest.mark.parametrize("a_format, b_format",
                         list(itertools.product(["mxfp8", "mxfp4"], repeat=2)) + [("nvfp4", "nvfp4")])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_mma_scaled_contig(M, N, K, a_format, b_format, BLOCK_N, BLOCK_K):
    if a_format in ["mxfp4", "nvfp4"] and b_format in ["mxfp4", "nvfp4"] and BLOCK_K <= 32:
        pytest.skip("BLOCK_K must be greater than 32 for fp4 formats")
    if a_format != b_format and BLOCK_K < 128:
        pytest.skip("BLOCK_K must be at least 128 for mixed precision operands")
    torch.manual_seed(0)
    A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
    B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
    BLOCK_M = 128
    VEC_SIZE = 16 if a_format == "nvfp4" else 32
    A_scale = relayout_scales_contiguous(A_scale, BLOCK_M, BLOCK_K, VEC_SIZE)
    B_scale = relayout_scales_contiguous(B_scale, BLOCK_N, BLOCK_K, VEC_SIZE)
    C_ref = A_ref @ B_ref.T
    C = mma_scaled_contig(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K)
    torch.testing.assert_close(C_ref, C.to(torch.float32), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    M, N, K = 8192, 8192, 8192
    BLOCK_M, BLOCK_N = 128, 256
    print(f"Benchmarking mma_scaled_contiguous ({M=}, {N=}, {K=})")
    print("===============================================================")
    print("|    format     |   tflops/s   |")
    print("|---------------|--------------|")
    for a_format, b_format in formats:
        A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
        B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
        # Use BLOCK_K=256 when both operands are fp4, otherwise use BLOCK_K=128.
        BLOCK_K = 256 if "fp4" in a_format and "fp4" in b_format else 128
        VEC_SIZE = 16 if a_format == "nvfp4" else 32

        A_scale = relayout_scales_contiguous(A_scale, BLOCK_M, BLOCK_K, VEC_SIZE)
        B_scale = relayout_scales_contiguous(B_scale, BLOCK_N, BLOCK_K, VEC_SIZE)

        ms = triton.testing.do_bench_cudagraph(
            lambda: mma_scaled_contig(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K))
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"| {a_format} x {b_format} | {tflops_per_sec:>8.2f}     |")
    print()
```

基准测试结果如下：

| 数据格式（`format`） | 实测算力（`tflops/s`） |
| :--- | :---: |
| `mxfp8 x mxfp8` | 663.28 |
| `mxfp4 x mxfp4` | 1435.05 |
| `mxfp8 x mxfp4` | 741.82 |
| `nvfp4 x nvfp4` | 1303.69 |

这是一次极其显著的提速！仅仅通过改变缩放因子在全局内存中的布局，让内核内层循环能够高效连续加载缩放因子，我们就实现了 **20 倍**的性能提升。此前 `simple_mma_scaled` 之所以性能惨不忍睹，根源在于低效的跨步缩放加载严重冲刷并抖动了 L2 缓存（Thrashing the L2 Cache）。

---

## 三、5D 打包块布局与 TMA 异步加载缩放因子（`mma_scaled_packed_block`）

接下来我们可以进一步考虑使用 **TMA（Tensor Memory Accelerator）**来加载缩放因子。为此，我们为缩放因子选用一种称为**“打包块（Packed Block）”**的 5D 全局内存布局。对于矩阵 $A$，该 5D 布局的形状为：

```text
[M // (32 * 4), K // (VEC_SIZE * 4), 32, 4, 4]
```

通过这一布局，在沿 $K$ 分块遍历的矩阵乘法内层循环中，针对矩阵 $A$ 的每一个 `[BLOCK_M, BLOCK_K]` 子块，张量核 MMA 指令都可以沿 $M$ 轴连续访问一整块 128 行的缩放因子。在构造 5D TMA 描述符时，我们将末尾 `32 × 4 × 4 = 512` 字节重塑为 `[1, REP_MN, REP_K, 2, 256]`：将最内层维度设为 **256 字节**能够更好地利用 L2 缓存，同时避免 TMA 引擎在 `32 × 16` 视图下被迫发射大量细碎的小事务（16 字节消息）。注意该 5D 重排方案隐含了最小分块约束：`BLOCK_N >= 128` 且 `BLOCK_K >= VEC_SIZE * 4`（`nvfp4` 为 64，MX 格式为 128）。

稍后在 GPU 内核中，我们会在逻辑上对缩放因子进行反重排（Permute + Reshape），还原为 `tcgen05_mma_scaled` 所需的 2D 布局。为了避免手工反推共享内存加载到寄存器时的精确布局，我们使用了 `gl.AutoLayout()` 加载缩放因子并执行反重排，最后通过 `gl.set_auto_layout(..., a_scale_layout)` 锚定目标 TMEM 寄存器布局，交由编译器反向推导并求解最优布局。

```python
def align_to(a, b):
    # Return next multiple of `b` greater than or equal to `a`.
    return triton.cdiv(a, b) * b


def swizzle_scales_packed_block(scales: torch.Tensor, VEC_SIZE: int):
    # When the scale tensor is not an even multiple of [128, 4], we need to pad
    # the scale tensor so it can use the packed block format.
    PAD_MN = align_to(scales.shape[0], 128) - scales.shape[0]
    PAD_K = align_to(scales.shape[1], 4) - scales.shape[1]
    scales = torch.nn.functional.pad(scales, (0, PAD_K, 0, PAD_MN))

    MN, SCALE_K = scales.shape[0], scales.shape[1]
    REP_MN = MN // 128
    REP_K = SCALE_K // 4
    scales = scales.reshape(REP_MN, 4, 32, REP_K, 4)
    scales = scales.permute(0, 3, 2, 1, 4)
    return scales.contiguous()


def make_scales_descriptor(scales: torch.Tensor, BLOCK_MN: int, BLOCK_K: int, VEC_SIZE: int):
    # Note that this 5D swizzling scheme has minimum block size requirements
    # of BLOCK_N >= 128 and BLOCK_K >= VEC_SIZE * 4 (64 for nvfp4 and 128 for MX).
    REP_MN = BLOCK_MN // 128
    REP_K = BLOCK_K // (VEC_SIZE * 4)
    # Use a 5D TMA descriptor with block shape [1, rep_m, rep_k, 2, 256] of uint8
    # elements. With 256 bytes along the inner dimension, we better utilize the
    # L2 cache and don't require the TMA engine to emit many small messages (16B)
    # as it would with 32x16xu8.
    block_shape = [1, REP_MN, REP_K, 2, 256]
    scales = scales.reshape(1, scales.shape[0], scales.shape[1], 2, 256)
    IS_NVFP4 = scales.dtype == torch.float8_e4m3fn
    layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.float8e4nv if IS_NVFP4 else gl.uint8)
    return TensorDescriptor.from_tensor(scales, block_shape, layout)


@gluon.jit
def unswizzle_scales_packed_block(scales, BLOCK_MN: gl.constexpr, BLOCK_K: gl.constexpr, VEC_SIZE: gl.constexpr):
    # Unswizzle the scales subtile from its packed block layout.
    scales = scales.reshape(scales.shape[1], scales.shape[2], 32, 4, 4)
    scales = scales.permute(0, 3, 2, 1, 4)
    return scales.reshape(BLOCK_MN, BLOCK_K // VEC_SIZE)


@gluon.jit
def mma_scaled_packed_block_kernel(a_desc, b_desc, c_desc, a_scale_desc, b_scale_desc, VEC_SIZE: gl.constexpr):
    # ======= Begin unchanged code from `simple_mma_scaled_kernel` =======
    A_IS_FP4: gl.constexpr = a_desc.dtype == gl.uint8
    B_IS_FP4: gl.constexpr = b_desc.dtype == gl.uint8
    A_ELEM_PER_BYTE: gl.constexpr = 2 if A_IS_FP4 else 1
    B_ELEM_PER_BYTE: gl.constexpr = 2 if B_IS_FP4 else 1
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    K = a_desc.shape[1] * A_ELEM_PER_BYTE

    a_smem = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_type.shape, b_desc.layout)

    scale_layout: gl.constexpr = TensorMemoryScalesLayout()
    a_scale_tmem = allocate_tensor_memory(a_scale_desc.dtype, [BLOCK_M, BLOCK_K // VEC_SIZE], scale_layout)
    b_scale_tmem = allocate_tensor_memory(b_scale_desc.dtype, [BLOCK_N, BLOCK_K // VEC_SIZE], scale_layout)
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)
    use_acc = False

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.init(mma_bar, count=1)
    phase = 0
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    # ======= End unchanged code from `simple_mma_scaled_kernel` =======

    # Allocate shared memory to TMA load the scales.
    a_scale_smem = gl.allocate_shared_memory(a_scale_desc.dtype, a_scale_desc.block_type.shape, a_scale_desc.layout)
    b_scale_smem = gl.allocate_shared_memory(b_scale_desc.dtype, b_scale_desc.block_type.shape, b_scale_desc.layout)
    REP_M: gl.constexpr = a_scale_desc.block_type.shape[1]
    REP_N: gl.constexpr = b_scale_desc.block_type.shape[1]
    A_REP_K: gl.constexpr = a_scale_desc.block_type.shape[2]
    B_REP_K: gl.constexpr = b_scale_desc.block_type.shape[2]
    # Index the M and N subtiles along REP_M.
    off_m_a_scale = pid_m * REP_M
    off_n_b_scale = pid_n * REP_N

    for k in range(0, K, BLOCK_K):
        off_k_a = k // A_ELEM_PER_BYTE
        off_k_b = k // B_ELEM_PER_BYTE
        # Index the K subtile along REP_K for each scale.
        off_k_a_scale = (k // BLOCK_K) * A_REP_K
        off_k_b_scale = (k // BLOCK_K) * B_REP_K

        mbarrier.expect(
            bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes + a_scale_desc.block_type.nbytes +
            b_scale_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, off_k_a], bar, a_smem)
        tma.async_load(b_desc, [off_n, off_k_b], bar, b_smem)
        tma.async_load(a_scale_desc, [0, off_m_a_scale, off_k_a_scale, 0, 0], bar, a_scale_smem)
        tma.async_load(b_scale_desc, [0, off_n_b_scale, off_k_b_scale, 0, 0], bar, b_scale_smem)
        mbarrier.wait(bar, phase)

        # We know the destination 2D layout of the scales required to store them
        # into tensor memory. You could work backwards to figure out the layout with
        # which to load the scales from shared memory such that after unswizzling,
        # they have the right 2D layout for the store to TMEM. Instead, we will use
        # AutoLayout to let the compiler backwards propagate the layout.
        a_scale_layout: gl.constexpr = a_scale_tmem.get_reg_layout()
        b_scale_layout: gl.constexpr = b_scale_tmem.get_reg_layout()

        # Load the scales with AutoLayout. Subsequent operations, including the unswizzling,
        # will be generic over the layout.
        a_scale = a_scale_smem.load(gl.AutoLayout())
        b_scale = b_scale_smem.load(gl.AutoLayout())
        a_scale = unswizzle_scales_packed_block(a_scale, BLOCK_M, BLOCK_K, VEC_SIZE)
        b_scale = unswizzle_scales_packed_block(b_scale, BLOCK_N, BLOCK_K, VEC_SIZE)

        # Use `set_auto_layout` with the concrete scale layouts to create an anchor.
        # The compiler will propagate the layout backwards to resolve the auto layouts.
        a_scale = gl.set_auto_layout(a_scale, a_scale_layout)
        b_scale = gl.set_auto_layout(b_scale, b_scale_layout)

        # ======= Begin unchanged code from `simple_mma_scaled_kernel` =======
        a_scale_tmem.store(a_scale)
        b_scale_tmem.store(b_scale)

        a_format: gl.constexpr = "e2m1" if A_IS_FP4 else "e4m3"
        b_format: gl.constexpr = "e2m1" if B_IS_FP4 else "e4m3"
        tcgen05_mma_scaled(a_smem, b_smem.permute((1, 0)), acc_tmem, a_scale_tmem, b_scale_tmem, a_format, b_format,
                           use_acc=use_acc)
        tcgen05_commit(mma_bar)
        mbarrier.wait(mma_bar, phase)
        use_acc = True
        phase ^= 1

    mbarrier.invalidate(bar)
    mbarrier.invalidate(mma_bar)
    acc = acc_tmem.load()
    acc = acc.to(c_desc.dtype)
    acc_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)
    acc_smem.store(acc)
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], acc_smem)
    tma.store_wait(0, deps=[acc_smem])
    # ======= End unchanged code from `simple_mma_scaled_kernel` =======


def mma_scaled_packed_block(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K, out_dtype=torch.float16):
    M, N = A.shape[0], B.shape[0]
    MIXED_PREC = A.dtype != B.dtype
    A_desc = make_operand_descriptor(A, BLOCK_M, BLOCK_K, MIXED_PREC)
    B_desc = make_operand_descriptor(B, BLOCK_N, BLOCK_K, MIXED_PREC)
    A_scale_desc = make_scales_descriptor(A_scale, BLOCK_M, BLOCK_K, VEC_SIZE)
    B_scale_desc = make_scales_descriptor(B_scale, BLOCK_N, BLOCK_K, VEC_SIZE)
    C_desc = make_output_descriptor(M, N, out_dtype, BLOCK_M, BLOCK_N)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    mma_scaled_packed_block_kernel[grid](A_desc, B_desc, C_desc, A_scale_desc, B_scale_desc, VEC_SIZE)
    return C_desc.base


@pytest.mark.parametrize("M, N, K", [(2048, 2048, 4096)])
@pytest.mark.parametrize("BLOCK_N", [128, 256])
@pytest.mark.parametrize("BLOCK_K", [128, 256, 512])
@pytest.mark.parametrize("a_format, b_format",
                         list(itertools.product(["mxfp8", "mxfp4"], repeat=2)) + [("nvfp4", "nvfp4")])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_mma_scaled_packed_block(M, N, K, a_format, b_format, BLOCK_N, BLOCK_K):
    torch.manual_seed(0)
    A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
    B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
    BLOCK_M = 128
    VEC_SIZE = 16 if a_format == "nvfp4" else 32
    A_scale = swizzle_scales_packed_block(A_scale, VEC_SIZE)
    B_scale = swizzle_scales_packed_block(B_scale, VEC_SIZE)
    C_ref = A_ref @ B_ref.T
    C = mma_scaled_packed_block(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K)
    torch.testing.assert_close(C_ref, C.to(torch.float32), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    M, N, K = 8192, 8192, 8192
    BLOCK_M, BLOCK_N = 128, 256
    print(f"Benchmarking mma_scaled_packed_block ({M=}, {N=}, {K=})")
    print("===============================================================")
    print("|    format     |   tflops/s   |")
    print("|---------------|--------------|")
    for a_format, b_format in formats:
        A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
        B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
        # Use BLOCK_K=256 when both operands are fp4, otherwise use BLOCK_K=128.
        BLOCK_K = 256 if "fp4" in a_format and "fp4" in b_format else 128
        VEC_SIZE = 16 if a_format == "nvfp4" else 32

        A_scale = swizzle_scales_packed_block(A_scale, VEC_SIZE)
        B_scale = swizzle_scales_packed_block(B_scale, VEC_SIZE)

        ms = triton.testing.do_bench_cudagraph(
            lambda: mma_scaled_packed_block(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K))
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"| {a_format} x {b_format} | {tflops_per_sec:>8.2f}     |")
    print()
```

基准测试结果如下：

| 数据格式（`format`） | 实测算力（`tflops/s`） |
| :--- | :---: |
| `mxfp8 x mxfp8` | 900.97 |
| `mxfp4 x mxfp4` | 2081.76 |
| `mxfp8 x mxfp4` | 1000.48 |
| `nvfp4 x nvfp4` | 2002.05 |

通过使用 TMA 加载缩放因子，我们又获得了约 **35%** 的提速。TMA 可以更高效地搬运大块连续内存；同时由于 TMA 将缩放因子直接送入共享内存，我们免去了原先大部分 `convert_layout` 的重排开销。

---

## 四、共享内存零拷贝反重排与 `tcgen05_copy` 布局兼容性验证

不过在上面的实现中，我们仍然需要将缩放因子经由寄存器中转一次（`smem -> registers -> tmem`），才能将其从共享内存搬入张量内存。接下来，我们可以应用在上一篇教程（Gluon Tutorial 10）中学到的 **`tcgen05_copy`** 指令，将缩放因子直接从共享内存异步拷贝至张量内存。

为了省去寄存器中转，我们可以直接对**共享内存描述符**本身执行逻辑视图变换（`reshape` 与 `permute`），以生成撤销打包重排的新布局视图——其步骤正好与当初生成 5D 打包块重排的顺序相反：

```python
@gluon.jit
def unswizzle_scales_shared_memory(smem, BLOCK_MN: gl.constexpr, BLOCK_K: gl.constexpr, VEC_SIZE: gl.constexpr):
    smem = smem.reshape((smem.shape[1], smem.shape[2], 32, 4, 4))
    smem = smem.permute((0, 3, 2, 1, 4))
    return smem.reshape((BLOCK_MN, BLOCK_K // VEC_SIZE))
```

但这样变换后的共享内存描述符最终会呈现什么布局？它是否与 `tcgen05_copy` 硬件指令兼容？我们可以编写一个轻量桩内核（Stub Kernel），利用 `gl.static_print` 在编译期打印 `constexpr` 布局来进行检查：

```python
@gluon.jit
def scales_layout_test(scales_desc, BLOCK_M: gl.constexpr, BLOCK_K: gl.constexpr, VEC_SIZE: gl.constexpr):
    smem = gl.allocate_shared_memory(scales_desc.dtype, scales_desc.block_type.shape, scales_desc.layout)
    gl.static_print(smem.type.layout)
    # We don't plan to execute this kernel, so we can use `smem` uninitialized
    # to get the forward type propagation to inspect the layout.
    smem = unswizzle_scales_shared_memory(smem, BLOCK_M, BLOCK_K, VEC_SIZE)
    gl.static_print(smem.type.layout)


if __name__ == "__main__":
    M, K = 2048, 4096
    BLOCK_M, BLOCK_K = 128, 256
    VEC_SIZE = 32
    scales = torch.empty(M, K, device="cuda", dtype=torch.uint8)
    scales = swizzle_scales_packed_block(scales, VEC_SIZE)
    scales_desc = make_scales_descriptor(scales, BLOCK_M, BLOCK_K, VEC_SIZE)
    # Invoke warmup to compile the kernel and resolve constexprs. Pass
    # TRITON_ALWAYS_COMPILE=1 to force recompilation as warmup will not run if
    # the kernel is in the cache.
    scales_layout_test.warmup(scales_desc, BLOCK_M, BLOCK_K, VEC_SIZE, grid=(1, ))
```

编译器打印出的变换前后布局如下：

```python
NVMMASharedLayout(
    swizzle_byte_width=0,
    element_bitwidth=8,
    rank=5,
    transposed=False,
    fp4_padded=False,
    cga_layout=[]
)

SharedLinearLayout(
   offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]],
   block_bases=[],
   alignment=128
)
```

要确认该线性布局是否与 `tcgen05_copy` 兼容，常规做法是查阅 PTX 文档；但手工推演线性布局（Linear Layout）往往容易出错。更务实的验证办法是直接将其喂给 `tcgen05_copy` 并观察编译器是否报错：

```python
@gluon.jit
def tcgen05_copy_layout_test(smem_layout: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_K: gl.constexpr,
                             VEC_SIZE: gl.constexpr):
    smem = gl.allocate_shared_memory(gl.uint8, (BLOCK_M, BLOCK_K // VEC_SIZE), smem_layout)
    tmem = allocate_tensor_memory(gl.uint8, (BLOCK_M, BLOCK_K // VEC_SIZE), TensorMemoryScalesLayout())
    tcgen05_copy(smem, tmem)


if __name__ == "__main__":
    layout = gl.SharedLinearLayout(
        offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]],
        block_bases=[], alignment=128)
    BLOCK_M, BLOCK_K = 128, 256
    VEC_SIZE = 32
    tcgen05_copy_layout_test.warmup(layout, BLOCK_M, BLOCK_K, VEC_SIZE, grid=(1, ))
```

上述编译测试无任何错误，证明该布局完全兼容 `tcgen05_copy`。如果不兼容，编译器将抛出如下错误：

```text
failed to find valid tcgen05.copy layout from shared memory descriptor
```

例如，`gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)` 不兼容该指令，就会触发上述错误。同样地，如果将原始 5D 共享内存布局的 `swizzle_byte_width` 设为非零值，反重排得到的布局也会触发相同错误。也就是说，**针对 `NVMMASharedLayout`，我们必须关闭 Swizzling（`swizzle_byte_width=0`）才能配合 `tcgen05_copy` 使用**。

这套针对缩放因子的 5D 打包块布局，正是专门为了同时满足两项硬件需求而设计的：**在全局内存到共享内存方向兼容 TMA 高效大块加载；在共享内存内逻辑反重排后，恰好生成与 `tcgen05_copy` 兼容的线性布局**。

关于缩放因子硬件布局的更详细规范，可参考 NVIDIA 官方文档：

1. PTX ISA 规范：[tcgen05 MMA Scale Factor A Layout 1x](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x)
2. cuBLAS 文档：[Block Scaling Factors Layout](https://docs.nvidia.com/cuda/cublas/#d-block-scaling-factors-layout)

---

## 五、基于 `tcgen05_copy` 异步搬运缩放因子（`mma_scaled_tcgen05_copy`）

掌握上述布局约束后，我们就可以改写内核以启用 `tcgen05_copy`。关键改动有两点：

1. 在主机端通过 `dataclasses.replace` 将 `A_scale_desc` 和 `B_scale_desc` 的共享内存布局显式替换为关闭 Swizzle 的 5D `NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=5)`；
2. 在内核内直接调用 `unswizzle_scales_shared_memory` 得到兼容的共享内存描述符视图，再发射 `tcgen05_copy(a_scale, a_scale_tmem)` 与 `tcgen05_copy(b_scale, b_scale_tmem)`。由于 `tcgen05_copy` 与 `tcgen05_mma_scaled` 在 SM 的张量核流水线（Tensor Pipe）上**隐式按序流水化**，两者之间无需插入任何显式同步屏障。

```python
@gluon.jit
def mma_scaled_tcgen05_copy_kernel(a_desc, b_desc, c_desc, a_scale_desc, b_scale_desc, VEC_SIZE: gl.constexpr):
    # ======= Begin unchanged code from `mma_scaled_packed_block_kernel` =======
    A_IS_FP4: gl.constexpr = a_desc.dtype == gl.uint8
    B_IS_FP4: gl.constexpr = b_desc.dtype == gl.uint8
    A_ELEM_PER_BYTE: gl.constexpr = 2 if A_IS_FP4 else 1
    B_ELEM_PER_BYTE: gl.constexpr = 2 if B_IS_FP4 else 1
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    K = a_desc.shape[1] * A_ELEM_PER_BYTE

    a_smem = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_type.shape, b_desc.layout)

    scale_layout: gl.constexpr = TensorMemoryScalesLayout()
    a_scale_tmem = allocate_tensor_memory(a_scale_desc.dtype, [BLOCK_M, BLOCK_K // VEC_SIZE], scale_layout)
    b_scale_tmem = allocate_tensor_memory(b_scale_desc.dtype, [BLOCK_N, BLOCK_K // VEC_SIZE], scale_layout)
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)
    use_acc = False

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.init(mma_bar, count=1)
    phase = 0
    pid_m = gl.program_id(0)
    pid_n = gl.program_id(1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    a_scale_smem = gl.allocate_shared_memory(a_scale_desc.dtype, a_scale_desc.block_type.shape, a_scale_desc.layout)
    b_scale_smem = gl.allocate_shared_memory(b_scale_desc.dtype, b_scale_desc.block_type.shape, b_scale_desc.layout)
    REP_M: gl.constexpr = a_scale_desc.block_type.shape[1]
    REP_N: gl.constexpr = b_scale_desc.block_type.shape[1]
    A_REP_K: gl.constexpr = a_scale_desc.block_type.shape[2]
    B_REP_K: gl.constexpr = b_scale_desc.block_type.shape[2]
    off_m_a_scale = pid_m * REP_M
    off_n_b_scale = pid_n * REP_N

    for k in range(0, K, BLOCK_K):
        off_k_a = k // A_ELEM_PER_BYTE
        off_k_b = k // B_ELEM_PER_BYTE
        off_k_a_scale = (k // BLOCK_K) * A_REP_K
        off_k_b_scale = (k // BLOCK_K) * B_REP_K

        mbarrier.expect(
            bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes + a_scale_desc.block_type.nbytes +
            b_scale_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, off_k_a], bar, a_smem)
        tma.async_load(b_desc, [off_n, off_k_b], bar, b_smem)
        tma.async_load(a_scale_desc, [0, off_m_a_scale, off_k_a_scale, 0, 0], bar, a_scale_smem)
        tma.async_load(b_scale_desc, [0, off_n_b_scale, off_k_b_scale, 0, 0], bar, b_scale_smem)
        mbarrier.wait(bar, phase)

        # ======= End unchanged code from `mma_scaled_packed_block_kernel` =======

        # Unswizzle the scales in shared memory.
        a_scale = unswizzle_scales_shared_memory(a_scale_smem, BLOCK_M, BLOCK_K, VEC_SIZE)
        b_scale = unswizzle_scales_shared_memory(b_scale_smem, BLOCK_N, BLOCK_K, VEC_SIZE)
        # Issue the async copies to tensor memory. Recall `tcgen05_copy` is implicitly
        # pipelined with `tcgen05_mma_scaled`, so we don't need to explicitly
        # synchronize them.
        tcgen05_copy(a_scale, a_scale_tmem)
        tcgen05_copy(b_scale, b_scale_tmem)

        # ======= Begin unchanged code from `mma_scaled_packed_block_kernel` =======

        a_format: gl.constexpr = "e2m1" if A_IS_FP4 else "e4m3"
        b_format: gl.constexpr = "e2m1" if B_IS_FP4 else "e4m3"
        tcgen05_mma_scaled(a_smem, b_smem.permute((1, 0)), acc_tmem, a_scale_tmem, b_scale_tmem, a_format, b_format,
                           use_acc=use_acc)
        tcgen05_commit(mma_bar)
        mbarrier.wait(mma_bar, phase)
        use_acc = True
        phase ^= 1

    mbarrier.invalidate(bar)
    mbarrier.invalidate(mma_bar)
    acc = acc_tmem.load()
    acc = acc.to(c_desc.dtype)
    acc_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)
    acc_smem.store(acc)
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], acc_smem)
    tma.store_wait(0, deps=[acc_smem])
    # ======= End unchanged code from `mma_scaled_packed_block_kernel` =======


def mma_scaled_tcgen05_copy(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K, out_dtype=torch.float16):
    M, N = A.shape[0], B.shape[0]
    MIXED_PREC = A.dtype != B.dtype
    A_desc = make_operand_descriptor(A, BLOCK_M, BLOCK_K, MIXED_PREC)
    B_desc = make_operand_descriptor(B, BLOCK_N, BLOCK_K, MIXED_PREC)
    C_desc = make_output_descriptor(M, N, out_dtype, BLOCK_M, BLOCK_N)
    A_scale_desc = make_scales_descriptor(A_scale, BLOCK_M, BLOCK_K, VEC_SIZE)
    B_scale_desc = make_scales_descriptor(B_scale, BLOCK_N, BLOCK_K, VEC_SIZE)

    # Replace the TMA descriptor layouts to have no swizzling in order for the
    # unswizzled layout to be compatible with `tcgen05_copy`.
    no_swizzle_layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=5)
    A_scale_desc = replace(A_scale_desc, layout=no_swizzle_layout)
    B_scale_desc = replace(B_scale_desc, layout=no_swizzle_layout)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    mma_scaled_tcgen05_copy_kernel[grid](A_desc, B_desc, C_desc, A_scale_desc, B_scale_desc, VEC_SIZE)
    return C_desc.base


@pytest.mark.parametrize("M, N, K", [(2048, 2048, 4096)])
@pytest.mark.parametrize("BLOCK_N", [128, 256])
@pytest.mark.parametrize("BLOCK_K", [128, 256, 512])
@pytest.mark.parametrize("a_format, b_format",
                         list(itertools.product(["mxfp8", "mxfp4"], repeat=2)) + [("nvfp4", "nvfp4")])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_mma_scaled_tcgen05_copy(M, N, K, a_format, b_format, BLOCK_N, BLOCK_K):
    torch.manual_seed(0)
    A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
    B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
    BLOCK_M = 128
    VEC_SIZE = 16 if a_format == "nvfp4" else 32
    A_scale = swizzle_scales_packed_block(A_scale, VEC_SIZE)
    B_scale = swizzle_scales_packed_block(B_scale, VEC_SIZE)
    C_ref = A_ref @ B_ref.T
    C = mma_scaled_tcgen05_copy(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K)
    torch.testing.assert_close(C_ref, C.to(torch.float32), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    M, N, K = 8192, 8192, 8192
    BLOCK_M, BLOCK_N = 128, 256
    print(f"Benchmarking mma_scaled_tcgen05_copy ({M=}, {N=}, {K=})")
    print("===============================================================")
    print("|    format     |   tflops/s   |")
    print("|---------------|--------------|")
    for a_format, b_format in formats:
        A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
        B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
        # Use BLOCK_K=256 when both operands are fp4, otherwise use BLOCK_K=128.
        BLOCK_K = 256 if "fp4" in a_format and "fp4" in b_format else 128
        VEC_SIZE = 16 if a_format == "nvfp4" else 32

        A_scale = swizzle_scales_packed_block(A_scale, VEC_SIZE)
        B_scale = swizzle_scales_packed_block(B_scale, VEC_SIZE)

        ms = triton.testing.do_bench_cudagraph(
            lambda: mma_scaled_tcgen05_copy(A, B, A_scale, B_scale, VEC_SIZE, BLOCK_M, BLOCK_N, BLOCK_K))
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"| {a_format} x {b_format} | {tflops_per_sec:>8.2f}     |")
    print()
```

基准测试结果如下：

| 数据格式（`format`） | 实测算力（`tflops/s`） |
| :--- | :---: |
| `mxfp8 x mxfp8` | 929.07 |
| `mxfp4 x mxfp4` | 2147.76 |
| `mxfp8 x mxfp4` | 1035.60 |
| `nvfp4 x nvfp4` | 2092.39 |

引入 `tcgen05_copy` 后我们看到了温和但扎实的提速（更关键的是彻底解放了寄存器与 warp 搬运指令，为流水线与 Warp 特化扫清障碍）。为了释放剩余的硬件性能潜力，下面我们将分别实现**软件流水线化（Software Pipelined）**与**Warp 特化（Warp-Specialized）**版本的持久化块缩放矩阵乘法。

---

## 六、抽象异步缩放 MMA 原语与软件流水线持久化内核（`mma_scaled_pipelined_kernel`）

在编写流水线之前，先观察一个优雅的抽象规律：**将缩放因子通过 `tcgen05_copy` 拷入 TMEM、紧接着发射 `tcgen05_mma_scaled`** 这一组合，整体上可以抽象为**单条接收 4 个共享内存输入（`a_smem`、`b_smem`、`a_scale_smem`、`b_scale_smem`）的异步 MMA 指令**！由此，我们可以完全沿用普通异步 MMA（如 `tcgen05_mma`）的流水线化与 Warp 特化范式对其进行编排。

核心辅助函数与软件流水线内核的设计要点：

1. **`async_mma_scaled_impl`**：将缩放因子的反重排、TMEM 分配、`tcgen05_copy` 以及 `tcgen05_mma_scaled` 封装为带谓词（`pred`）的统一原语。由于缩放因子的 TMEM 生命周期被张量核流水线按序隔离，无需将缩放 TMEM 分配提升到循环外部。
2. **`issue_loads` 与 `issue_mma`**：将复杂的子字节与 5D 缩放索引封装在 `issue_loads` 中（编译器会自动执行循环不变量外提 LICM，把不依赖 `k` 的 `pid_m * BLOCK_M` 等提出内层循环，零性能损失）；`issue_mma` 等待加载屏障后调用 `async_mma_scaled_impl` 并提交 `tcgen05_commit`。
3. **TMEM 列容量约束与双缓冲策略**：当 `BLOCK_N == 256` 时，对 FP32 累加器做双缓冲将会吃满全部 **512 列** TMEM，导致没有剩余空间留给缩放因子的 TMEM；因此采用 `num_acc_buffers = 2 if BLOCK_N < 256 else 1`。
4. **Blackwell 相较 Hopper 的额外重叠优势**：因为 Blackwell 累加器驻留在 TMEM 中而非寄存器文件：
   - 当累加器**非双缓冲**（`num_acc_buffers == 1`）时，在当前分块最后一次 MMA 完成并从 TMEM 读出累加器到寄存器之后、发起 TMA 写回之前，经 `gl.barrier()` 即可立即启动下一个输出分块的首次 MMA；
   - 当累加器**双缓冲**（`num_acc_buffers == 2`）时，甚至可以在当前输出分块的最后一次 MMA 尚未完成之前，就提前启动下一个输出分块的首次 MMA！
5. **共享内存缓冲提示**：缩放因子的数据量比操作数小 `VEC_SIZE` 倍、加载延迟更低，理论上缩放因子可以使用比操作数更少的缓冲区以节省共享内存（官方将其留作读者练习）。

```python
@gluon.jit
def async_mma_scaled_impl(a_smem, b_smem, a_scale_smem, b_scale_smem, acc_tmem, use_acc, pred):
    A_ELEM_PER_BYTE: gl.constexpr = 2 if a_smem.dtype == gl.uint8 else 1
    BLOCK_M: gl.constexpr = a_smem.shape[0]
    BLOCK_N: gl.constexpr = b_smem.shape[0]
    BLOCK_K: gl.constexpr = a_smem.shape[1] * A_ELEM_PER_BYTE
    # Recall we use `uint8` to represent fp4 elements.
    VEC_SIZE: gl.constexpr = 32 if a_scale_smem.dtype == gl.uint8 else 16

    a_scale = unswizzle_scales_shared_memory(a_scale_smem, BLOCK_M, BLOCK_K, VEC_SIZE)
    b_scale = unswizzle_scales_shared_memory(b_scale_smem, BLOCK_N, BLOCK_K, VEC_SIZE)

    # We don't need to hoist the scales tensor memory allocations outside of the loop,
    # so we can pull them into this helper function.
    scale_layout: gl.constexpr = TensorMemoryScalesLayout()
    a_scale_tmem = allocate_tensor_memory(a_scale.dtype, a_scale.type.shape, scale_layout)
    b_scale_tmem = allocate_tensor_memory(b_scale.dtype, b_scale.type.shape, scale_layout)
    tcgen05_copy(a_scale, a_scale_tmem, pred=pred)
    tcgen05_copy(b_scale, b_scale_tmem, pred=pred)

    a_format: gl.constexpr = "e2m1" if a_smem.dtype == gl.uint8 else "e4m3"
    b_format: gl.constexpr = "e2m1" if b_smem.dtype == gl.uint8 else "e4m3"
    tcgen05_mma_scaled(a_smem, b_smem.permute((1, 0)), acc_tmem, a_scale_tmem, b_scale_tmem, a_format, b_format,
                       use_acc=use_acc, pred=pred)


# This helper function computes all the load indexing and issues the async loads
# based on the current `pid_m`, `pid_n`, and `k` indices. The compiler will run
# loop-invariant code motion to hoist code that does not depend on `k`, like
# `pid_m * BLOCK_M`, outside of the inner loop, so we can safely abstract the
# load indexing without performance loss.
#
# Encapsulating the load indexing logic will help keep our pipelined kernel code
# clean, as pipelining can get messy.
@gluon.jit
def issue_loads(producer, pid_m, pid_n, k, a_desc, b_desc, a_scale_desc, b_scale_desc, a_bufs, b_bufs, a_scale_bufs,
                b_scale_bufs, bars, pred):
    A_ELEM_PER_BYTE: gl.constexpr = 2 if a_desc.dtype == gl.uint8 else 1
    B_ELEM_PER_BYTE: gl.constexpr = 2 if b_desc.dtype == gl.uint8 else 1
    BLOCK_M: gl.constexpr = a_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = b_desc.block_type.shape[0]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    REP_M: gl.constexpr = a_scale_desc.block_type.shape[1]
    REP_N: gl.constexpr = b_scale_desc.block_type.shape[1]
    A_REP_K: gl.constexpr = a_scale_desc.block_type.shape[2]
    B_REP_K: gl.constexpr = b_scale_desc.block_type.shape[2]

    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    off_m_a_scale = pid_m * REP_M
    off_n_b_scale = pid_n * REP_N
    off_k_a = k // A_ELEM_PER_BYTE
    off_k_b = k // B_ELEM_PER_BYTE
    off_k_a_scale = (k // BLOCK_K) * A_REP_K
    off_k_b_scale = (k // BLOCK_K) * B_REP_K

    index = producer.index
    bar = bars.index(index)
    mbarrier.expect(
        bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes + a_scale_desc.block_type.nbytes +
        b_scale_desc.block_type.nbytes, pred)
    tma.async_load(a_desc, [off_m, off_k_a], bar, a_bufs.index(index), pred)
    tma.async_load(b_desc, [off_n, off_k_b], bar, b_bufs.index(index), pred)
    tma.async_load(a_scale_desc, [0, off_m_a_scale, off_k_a_scale, 0, 0], bar, a_scale_bufs.index(index), pred)
    tma.async_load(b_scale_desc, [0, off_n_b_scale, off_k_b_scale, 0, 0], bar, b_scale_bufs.index(index), pred)
    return producer.next(pred)


@gluon.jit
def issue_mma(consumer, c_bars, a_bufs, b_bufs, a_scale_bufs, b_scale_bufs, producer, p_bars, acc_tmem, use_acc, pred):
    c_index = consumer.index
    mbarrier.wait(c_bars.index(c_index), consumer.phase, pred)
    async_mma_scaled_impl(a_bufs.index(c_index), b_bufs.index(c_index), a_scale_bufs.index(c_index),
                          b_scale_bufs.index(c_index), acc_tmem, use_acc, pred)
    tcgen05_commit(p_bars.index(producer.index), pred)
    return consumer.next(pred), producer.next(pred)


@gluon.jit
def mma_scaled_pipelined_kernel(a_desc, b_desc, c_desc, a_scale_desc, b_scale_desc, num_buffers: gl.constexpr,
                                SchedulerImpl: gl.constexpr):
    A_ELEM_PER_BYTE: gl.constexpr = 2 if a_desc.dtype == gl.uint8 else 1
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    K = a_desc.shape[1] * A_ELEM_PER_BYTE

    a_bufs = gl.allocate_shared_memory(a_desc.dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(b_desc.dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
    # The scale loads are much smaller than the operand loads (by a factor of VEC_SIZE).
    # We could use fewer buffers for the scales than the operands to save shared memory
    # as the scale load latency is lower, but this is left as an exercise for the reader.
    a_scale_bufs = gl.allocate_shared_memory(a_scale_desc.dtype, [num_buffers] + a_scale_desc.block_type.shape,
                                             a_scale_desc.layout)
    b_scale_bufs = gl.allocate_shared_memory(b_scale_desc.dtype, [num_buffers] + b_scale_desc.block_type.shape,
                                             b_scale_desc.layout)
    acc_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)

    load_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(load_bars.index(i), count=1)
    load_producer = t8.Counter.create(0, num_buffers)
    load_consumer = t8.Counter.create(0, num_buffers)

    # If BLOCK_N=256, double-buffering the accumulator will use all 512 columns
    # of tensor memory, which leaves no room for the scales' tensor memory.
    num_acc_buffers: gl.constexpr = 2 if BLOCK_N < 256 else 1
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_bufs = allocate_tensor_memory(gl.float32, [num_acc_buffers, BLOCK_M, BLOCK_N], tmem_layout)
    acc_idx = 0

    # We double buffer the mma barriers so we can have 2 in flight simultaneously
    num_mma_bars: gl.constexpr = 2
    mma_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_mma_bars):
        mbarrier.init(mma_bars.index(i), count=1)
    mma_producer = t8.Counter.create(0, num_mma_bars)
    mma_consumer = t8.Counter.create(0, num_mma_bars)

    scheduler = SchedulerImpl.initialize(c_desc.shape[0], c_desc.shape[1], BLOCK_M, BLOCK_N)
    num_tiles = scheduler.get_num_tiles()

    # Peeled inner loop prologue. Use predicates to mask peeled iterations that
    # would be out-of-bounds if K is too small, but assume K > 0, i.e. we execute
    # at least one inner loop iteration.
    idx = 0
    pid_m, pid_n = scheduler.get_tile(idx)
    for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
        load_producer = issue_loads(load_producer, pid_m, pid_n, ki, a_desc, b_desc, a_scale_desc, b_scale_desc, a_bufs,
                                    b_bufs, a_scale_bufs, b_scale_bufs, load_bars, pred=ki < K)
    k = BLOCK_K * (num_buffers - 2)
    load_producer = issue_loads(load_producer, pid_m, pid_n, k, a_desc, b_desc, a_scale_desc, b_scale_desc, a_bufs,
                                b_bufs, a_scale_bufs, b_scale_bufs, load_bars, pred=k < K)

    load_consumer, mma_producer = issue_mma(load_consumer, load_bars, a_bufs, b_bufs, a_scale_bufs, b_scale_bufs,
                                            mma_producer, mma_bars, acc_bufs.index(acc_idx), use_acc=False, pred=True)
    for _ in range(num_tiles):
        for k in range(BLOCK_K * (num_buffers - 1), K, BLOCK_K):
            load_producer = issue_loads(load_producer, pid_m, pid_n, k, a_desc, b_desc, a_scale_desc, b_scale_desc,
                                        a_bufs, b_bufs, a_scale_bufs, b_scale_bufs, load_bars, pred=True)
            load_consumer, mma_producer = issue_mma(load_consumer, load_bars, a_bufs, b_bufs,
                                                    a_scale_bufs, b_scale_bufs, mma_producer, mma_bars,
                                                    acc_bufs.index(acc_idx), use_acc=True, pred=True)
            # Wait for the N-1th MMA to complete so we can keep issuing loads.
            mbarrier.wait(mma_bars.index(mma_consumer.index), mma_consumer.phase)
            mma_consumer = mma_consumer.next()

        # Peel the next prologue and fuse it with the pipeline drain loop.
        epilogue_pid_m, epilogue_pid_n = pid_m, pid_n
        idx += 1
        pid_m, pid_n = scheduler.get_tile(idx)
        has_next_tile = idx < num_tiles
        for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
            load_producer = issue_loads(load_producer, pid_m, pid_n, ki, a_desc, b_desc, a_scale_desc, b_scale_desc,
                                        a_bufs, b_bufs, a_scale_bufs, b_scale_bufs, load_bars, has_next_tile and ki < K)

            pred = K > ki + BLOCK_K
            load_consumer, mma_producer = issue_mma(load_consumer, load_bars, a_bufs, b_bufs,
                                                    a_scale_bufs, b_scale_bufs, mma_producer, mma_bars,
                                                    acc_bufs.index(acc_idx), use_acc=True, pred=pred)
            mbarrier.wait(mma_bars.index(mma_consumer.index), mma_consumer.phase, pred)
            mma_consumer = mma_consumer.next(pred)

        k = BLOCK_K * (num_buffers - 2)
        load_producer = issue_loads(load_producer, pid_m, pid_n, k, a_desc, b_desc, a_scale_desc, b_scale_desc, a_bufs,
                                    b_bufs, a_scale_bufs, b_scale_bufs, load_bars, pred=has_next_tile and k < K)
        cur_acc_buf = acc_bufs.index(acc_idx)

        # Compared to Hopper, we can overlap Blackwell MMAs a little bit more because
        # the accumulator is stored in tensor memory. When the accumulator is not
        # double-buffered, we will start the MMA of the next tile after loading the
        # final accumulator of the current tile, but before initiating the TMA store.
        # When the accumulator is double-buffered, we can the start first MMA of the next tile
        # before the last MMA of the current tile completes.
        if num_acc_buffers == 2:
            acc_idx ^= 1
            load_consumer, mma_producer = issue_mma(load_consumer, load_bars, a_bufs, b_bufs,
                                                    a_scale_bufs, b_scale_bufs, mma_producer, mma_bars,
                                                    acc_bufs.index(acc_idx), use_acc=False, pred=has_next_tile)
        mbarrier.wait(mma_bars.index(mma_consumer.index), mma_consumer.phase)
        mma_consumer = mma_consumer.next()
        acc = cur_acc_buf.load()
        if num_acc_buffers == 1:
            # Wait for all threads to finish loading from accumulator
            gl.barrier()
            load_consumer, mma_producer = issue_mma(load_consumer, load_bars, a_bufs, b_bufs,
                                                    a_scale_bufs, b_scale_bufs, mma_producer, mma_bars,
                                                    acc_bufs.index(acc_idx), use_acc=False, pred=has_next_tile)

        acc = acc.to(c_desc.dtype)
        # Pipeline the store by waiting for the previous store to complete.
        tma.store_wait(0, deps=[acc_smem])
        acc_smem.store(acc)
        fence_async_shared()
        tma.async_store(c_desc, [epilogue_pid_m * BLOCK_M, epilogue_pid_n * BLOCK_N], acc_smem)

    # Wait for the last store.
    tma.store_wait(0, deps=[acc_smem])
    for i in gl.static_range(num_buffers):
        mbarrier.invalidate(load_bars.index(i))
    for i in gl.static_range(num_mma_bars):
        mbarrier.invalidate(mma_bars.index(i))
```

---

## 七、Warp 特化持久化块缩放 GEMM（`mma_scaled_warp_specialized_kernel`）与最终性能基准

我们也提供了一个 Warp 特化（Warp-Specialized）实现示例。前文抽象好的 `issue_loads`、`issue_mma` 与 `async_mma_scaled_impl` 辅助函数极大地简化了 Warp 特化内核的编写：通过 `@gluon.aggregate` 结构体 `PartitionArgs` 统一传递描述符、多级缓冲和 `mbarrier` 句柄，并将工作拆分为 3 个并发角色分区：

- **Epilogue 分区**（默认主 Warp 组）：等待 `acc_ready_bars`，从 TMEM 加载累加器并立刻通过 `mbarrier.arrive(acc_empty_bars)` 释放 TMEM 槽位，随后完成类型转换与 TMA 异步写回；
- **MMA 分区**（1 个独立 Warp，分配 24 个寄存器）：等待 `acc_empty_bars`，在 $K$ 循环内调用 `issue_mma` 消费 `load_ready_bars` 并通过 `tcgen05_commit` 释放 `load_empty_bars`，整个分块归约完毕后提交 `acc_ready_bars`；
- **Load 分区**（1 个独立 Warp，分配 24 个寄存器）：等待 `load_empty_bars`，调用 `issue_loads` 异步发射操作数与缩放因子的 4 路 TMA 加载并触发 `load_ready_bars`。

```python
@gluon.aggregate
class PartitionArgs:
    a_desc: tma.tensor_descriptor
    b_desc: tma.tensor_descriptor
    c_desc: tma.tensor_descriptor
    a_scale_desc: tma.tensor_descriptor
    b_scale_desc: tma.tensor_descriptor
    a_bufs: gl.shared_memory_descriptor
    b_bufs: gl.shared_memory_descriptor
    a_scale_bufs: gl.shared_memory_descriptor
    b_scale_bufs: gl.shared_memory_descriptor
    load_empty_bars: gl.shared_memory_descriptor
    load_ready_bars: gl.shared_memory_descriptor
    acc_bufs: tensor_memory_descriptor
    acc_empty_bars: gl.shared_memory_descriptor
    acc_ready_bars: gl.shared_memory_descriptor
    SchedulerImpl: gl.constexpr

    BLOCK_M: gl.constexpr
    BLOCK_N: gl.constexpr
    BLOCK_K: gl.constexpr
    M: gl.tensor
    N: gl.tensor
    K: gl.tensor


@gluon.jit
def mma_scaled_load_partition(p):
    state = t8.Counter.create(1, p.load_empty_bars.shape[0])
    scheduler = p.SchedulerImpl.initialize(p.M, p.N, p.BLOCK_M, p.BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        for k in range(0, p.K, p.BLOCK_K):
            mbarrier.wait(p.load_empty_bars.index(state.index), state.phase)
            state = issue_loads(state, pid_m, pid_n, k, p.a_desc, p.b_desc, p.a_scale_desc, p.b_scale_desc, p.a_bufs,
                                p.b_bufs, p.a_scale_bufs, p.b_scale_bufs, p.load_ready_bars, pred=True)


@gluon.jit
def mma_scaled_mma_partition(p):
    load_state = t8.Counter.create(0, p.load_empty_bars.shape[0])
    acc_state = t8.Counter.create(1, p.acc_empty_bars.shape[0])
    scheduler = p.SchedulerImpl.initialize(p.M, p.N, p.BLOCK_M, p.BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        mbarrier.wait(p.acc_empty_bars.index(acc_state.index), acc_state.phase)
        acc_buf = p.acc_bufs.index(acc_state.index)
        use_acc = False
        for k in range(0, p.K, p.BLOCK_K):
            _, load_state = issue_mma(load_state, p.load_ready_bars, p.a_bufs, p.b_bufs, p.a_scale_bufs, p.b_scale_bufs,
                                      load_state, p.load_empty_bars, acc_buf, use_acc, pred=True)
            use_acc = True
        tcgen05_commit(p.acc_ready_bars.index(acc_state.index))
        acc_state = acc_state.next()


@gluon.jit
def mma_scaled_epilogue_partition(p):
    acc_state = t8.Counter.create(0, p.acc_empty_bars.shape[0])
    acc_smem = gl.allocate_shared_memory(p.c_desc.dtype, p.c_desc.block_type.shape, p.c_desc.layout)
    scheduler = p.SchedulerImpl.initialize(p.M, p.N, p.BLOCK_M, p.BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        mbarrier.wait(p.acc_ready_bars.index(acc_state.index), acc_state.phase)
        acc = p.acc_bufs.index(acc_state.index).load()
        mbarrier.arrive(p.acc_empty_bars.index(acc_state.index), count=1)
        acc_state = acc_state.next()

        tma.store_wait(0, deps=[acc_smem])
        acc_smem.store(acc.to(p.c_desc.dtype))
        fence_async_shared()
        tma.async_store(p.c_desc, [pid_m * p.BLOCK_M, pid_n * p.BLOCK_N], acc_smem)
    tma.store_wait(0, deps=[acc_smem])


@gluon.jit
def mma_scaled_warp_specialized_kernel(a_desc, b_desc, c_desc, a_scale_desc, b_scale_desc, num_buffers: gl.constexpr,
                                       SchedulerImpl: gl.constexpr):
    A_ELEM_PER_BYTE: gl.constexpr = 2 if a_desc.dtype == gl.uint8 else 1
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1] * A_ELEM_PER_BYTE
    M = c_desc.shape[0]
    N = c_desc.shape[1]
    K = a_desc.shape[1] * A_ELEM_PER_BYTE

    a_bufs = gl.allocate_shared_memory(a_desc.dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(b_desc.dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
    a_scale_bufs = gl.allocate_shared_memory(a_scale_desc.dtype, [num_buffers] + a_scale_desc.block_type.shape,
                                             a_scale_desc.layout)
    b_scale_bufs = gl.allocate_shared_memory(b_scale_desc.dtype, [num_buffers] + b_scale_desc.block_type.shape,
                                             b_scale_desc.layout)
    load_empty_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    load_ready_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(load_empty_bars.index(i), count=1)
        mbarrier.init(load_ready_bars.index(i), count=1)

    num_acc_buffers: gl.constexpr = 2 if BLOCK_N < 256 else 1
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_bufs = allocate_tensor_memory(gl.float32, [num_acc_buffers, BLOCK_M, BLOCK_N], tmem_layout)
    acc_empty_bars = gl.allocate_shared_memory(gl.int64, [num_acc_buffers, 1], mbarrier.MBarrierLayout())
    acc_ready_bars = gl.allocate_shared_memory(gl.int64, [num_acc_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_acc_buffers):
        mbarrier.init(acc_empty_bars.index(i), count=1)
        mbarrier.init(acc_ready_bars.index(i), count=1)

    p = PartitionArgs(a_desc, b_desc, c_desc, a_scale_desc, b_scale_desc, a_bufs, b_bufs, a_scale_bufs, b_scale_bufs,
                      load_empty_bars, load_ready_bars, acc_bufs, acc_empty_bars, acc_ready_bars, SchedulerImpl,
                      BLOCK_M, BLOCK_N, BLOCK_K, M, N, K)
    gl.warp_specialize([
        (mma_scaled_epilogue_partition, (p, )),
        (mma_scaled_mma_partition, (p, )),
        (mma_scaled_load_partition, (p, )),
    ], [1, 1], [24, 24])


def mma_scaled(A, B, A_scale, B_scale, VEC_SIZE, impl_kernel, GROUP_SIZE_M=8, out_dtype=torch.float16):
    BLOCK_M = 128
    BLOCK_N = 256
    BLOCK_K = 128 if torch.float8_e4m3fn in [A.dtype, B.dtype] else 256
    SchedulerImpl = t7.GroupedPersistentTileScheduler(GROUP_SIZE_M)
    M, N = A.shape[0], B.shape[0]
    MIXED_PREC = A.dtype != B.dtype
    A_desc = make_operand_descriptor(A, BLOCK_M, BLOCK_K, MIXED_PREC)
    B_desc = make_operand_descriptor(B, BLOCK_N, BLOCK_K, MIXED_PREC)
    C_desc = make_output_descriptor(M, N, out_dtype, BLOCK_M, BLOCK_N)
    A_scale_desc = make_scales_descriptor(A_scale, BLOCK_M, BLOCK_K, VEC_SIZE)
    B_scale_desc = make_scales_descriptor(B_scale, BLOCK_N, BLOCK_K, VEC_SIZE)

    # Replace the TMA descriptor layouts to have no swizzling in order for the
    # unswizzled layout to be compatible with `tcgen05_copy`.
    no_swizzle_layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=5)
    A_scale_desc = replace(A_scale_desc, layout=no_swizzle_layout)
    B_scale_desc = replace(B_scale_desc, layout=no_swizzle_layout)

    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_pid = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_sms, num_pid), )
    # mma_scaled_pipelined_kernel[grid](A_desc, B_desc, C_desc, A_scale_desc, B_scale_desc, 3, SchedulerImpl)
    impl_kernel[grid](A_desc, B_desc, C_desc, A_scale_desc, B_scale_desc, 3, SchedulerImpl)
    return C_desc.base


@pytest.mark.parametrize("K", [128, 640, 704, 1152, 4096])
@pytest.mark.parametrize("M, N", [(2048, 2048), (500, 600), (128, 128), (8192, 8192)])
@pytest.mark.parametrize("a_format, b_format",
                         list(itertools.product(["mxfp8", "mxfp4"], repeat=2)) + [("nvfp4", "nvfp4")])
@pytest.mark.parametrize("impl_kernel", [mma_scaled_pipelined_kernel, mma_scaled_warp_specialized_kernel],
                         ids=("pipelined", "warp-specialized"))
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_mma_scaled_pipelined(M, N, K, a_format, b_format, impl_kernel):
    if a_format != b_format and K % 128 != 0:
        pytest.skip("fp4 packed tensor descriptor requires K to be a multiple of 128")
    torch.manual_seed(0)
    A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
    B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
    VEC_SIZE = 16 if a_format == "nvfp4" else 32
    A_scale = swizzle_scales_packed_block(A_scale, VEC_SIZE)
    B_scale = swizzle_scales_packed_block(B_scale, VEC_SIZE)
    C_ref = A_ref @ B_ref.T
    C = mma_scaled(A, B, A_scale, B_scale, VEC_SIZE, impl_kernel)
    torch.testing.assert_close(C_ref, C.to(torch.float32), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    M, N, K = 8192, 8192, 8192
    print(f"Benchmarking mma_scaled ({M=}, {N=}, {K=})")
    print("===============================================================")
    print("|    format     | pipelined tflops/s | warp-specialized tflops/s |")
    print("|---------------|--------------------|---------------------------|")
    for a_format, b_format in formats:
        A, A_scale, A_ref = random_quantized_tensor(M, K, a_format)
        B, B_scale, B_ref = random_quantized_tensor(N, K, b_format)
        # Use BLOCK_K=256 when both operands are fp4, otherwise use BLOCK_K=128.
        BLOCK_K = 256 if "fp4" in a_format and "fp4" in b_format else 128
        VEC_SIZE = 16 if a_format == "nvfp4" else 32

        A_scale = swizzle_scales_packed_block(A_scale, VEC_SIZE)
        B_scale = swizzle_scales_packed_block(B_scale, VEC_SIZE)

        ms = triton.testing.do_bench_cudagraph(
            lambda: mma_scaled(A, B, A_scale, B_scale, VEC_SIZE, mma_scaled_pipelined_kernel))
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"| {a_format} x {b_format} |           {tflops_per_sec:>8.2f} |", end="")

        ms = triton.testing.do_bench_cudagraph(
            lambda: mma_scaled(A, B, A_scale, B_scale, VEC_SIZE, mma_scaled_warp_specialized_kernel))
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"                  {tflops_per_sec:>8.2f} |")
    print()
```

### 最终基准性能对比与核心结论

在 $M = N = K = 8192$ 规模下，软件流水线版本与 Warp 特化版本的实测算力对比如下：

| 数据格式（`format`） | 软件流水线（`pipelined tflops/s`） | Warp 特化（`warp-specialized tflops/s`） |
| :--- | :---: | :---: |
| `mxfp8 x mxfp8` | 2018.58 | 2378.49 |
| `mxfp4 x mxfp4` | 3916.62 | 4870.97 |
| `mxfp8 x mxfp4` | 2144.05 | 2615.73 |
| `nvfp4 x nvfp4` | 3842.19 | 4846.83 |

正如预期，我们获得了极为惊人的性能飞跃——事实上，**4870.97 TFLOPS（4.87 PFLOPS）已经非常逼近 NVIDIA 宣称的 5 PFLOPS 硬件峰值**。

尽管在本例中软件流水线版本慢于 Warp 特化版本，但演示其完整实现依然极具价值：在部分特定工作负载场景下，显式软件流水线会比 Warp 特化表现更优；同时这也为我们展示了 Blackwell MMA 相较于 Hopper MMA 在累加器重叠执行上能够挖掘出的额外并行度。

我们同样证明了：借助 `tcgen05_copy`，可以将复杂的块缩放 MMA 抽象为单一的异步 MMA 原语，并完全沿用 `tcgen05_mma` 的方式实施软件流水线化或 Warp 特化。

**本教程核心要点总结**：

- **缩放因子的全局内存布局至关重要**，它对 L2 缓存行为与整体吞吐性能会产生数量级的影响（从 33 TFLOPS 到 663+ TFLOPS 乃至 4871 TFLOPS）。
- **`tcgen05_copy` 是将缩放因子异步送入张量内存（TMEM）的理想原语**，配合关闭 Swizzle 的 5D 打包块布局，实现了零寄存器中转与张量核管线隐式按序执行。
