本教程介绍如何在 **NVIDIA Blackwell 架构 GPU**（`sm_100`）上使用原生异步 **TMA Gather** 与 **TMA Scatter** 操作（底层对应 PTX `gather4` / `scatter4` 指令）。通过本节，你将系统掌握 `gl.nvidia.blackwell.tma.async_gather` 与 `gl.nvidia.blackwell.tma.async_scatter` 的张量描述符配置、行偏移张量（`x_offsets`）的线性布局（Linear Layout）约束、硬件边界对齐与非法指令排错（`cuda-gdb`），并最终实现一个将 Gather 与 Scatter 融合进持久化 `tcgen05` 流水线的矩阵乘法内核。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/09-tma-gather-scatter.py`，完整保留全部 662 行代码中的每一段可执行 Python/Gluon 源码（包含布局验证工具、基础 Gather/Scatter 内核与单元测试、非法指令捕获样例、以及融合持久化 GEMM 内核），并对全部文档字符串与注释进行逐段中文精译与结构化整理。

---

## 原生 TMA Gather 与 Scatter 概述

Blackwell GPU 上的原生异步 Gather 与 Scatter 操作在 Gluon 中分别通过 `gl.nvidia.blackwell.tma.async_gather` 和 `gl.nvidia.blackwell.tma.async_scatter` 函数暴露。

TMA Gather 和 Scatter 操作**仅支持 2D 张量描述符（2D Tensor Descriptors）**，且其块形状（Block Shape）的第一维**必须为 `1`**，即形如 `[1, BLOCK_Y]`。

### `async_gather` 语义

`async_gather` 接收一个 2D 张量描述符、一个一维行偏移张量（`x_offsets`）以及一个标量列偏移（`y_offset`）。若 2D 张量描述符的块形状为 `[1, BLOCK_Y]`，则 Gather 执行如下语义并返回一个 2D 张量：

```python
out = tensor_desc[x_offsets, y_offset:y_offset + BLOCK_Y]
```

其中 `out.shape` 为 `(x_offsets.shape[0], BLOCK_Y)`。换言之，`async_gather` 从张量描述符中加载 `x_offsets.shape[0]` 个**独立索引（Separately-Indexed）**的行片段，每行长度均为 `BLOCK_Y`，且均从列偏移 `y_offset` 开始。

### `async_scatter` 语义

`async_scatter` 接收一个 2D 张量描述符、一个一维行偏移张量（`x_offsets`）、一个标量列偏移（`y_offset`）以及一个 2D 源张量（`src`）。若 2D 张量描述符的块形状为 `[1, BLOCK_Y]`，则 Scatter 执行如下语义：

```python
tensor_desc[x_offsets, y_offset:y_offset + BLOCK_Y] = src
```

其中 `src.shape` 必须为 `(x_offsets.shape[0], BLOCK_Y)`。换言之，`async_scatter` 将 `src` 写入张量描述符中从 `y_offset` 开始、长度为 `BLOCK_Y` 的各个**独立索引**目标行。

### 异步代理与内存屏障（Async Proxy & Fences）

与常规的 `async_load` 和 `async_store` 相同，`async_gather` 和 `async_scatter` 均通过 **异步代理（Async Proxy）** 访问共享内存（Shared Memory），因此在通用代理（Generic Proxy）与异步代理交替访问同一片共享内存时，必须按需插入异步共享内存栅栏（如 `fence_async_shared()`）。

---

## 依赖导入、Blackwell 架构检测与持久化模块复用

下面的代码导入本教程所需的依赖项（包括用于检查线性布局的内部 IR 构建器 `ir, gluon_ir`、Hopper 的 `TensorDescriptor` 以及 Blackwell 的 `tma`、`mbarrier`、`fence_async_shared`），并复用了上一阶段 `07-persistence` 中的持久化调度器与 `MMAv5` 封装：

```python
import sys
import pytest
import torch
import triton
import importlib
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
from triton._C.libtriton import ir, gluon_ir

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import (tma, mbarrier, fence_async_shared)


def is_blackwell():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] == 10


if __name__ == "__main__" and not is_blackwell():
    raise RuntimeError("This tutorial requires a Blackwell NVIDIA GPU")

# Re-use utilities from the previous tutorials.
t7 = importlib.import_module("07-persistence")
```

---

## 行偏移张量（`x_offsets`）的布局约束

`async_gather` 与 `async_scatter` 对一维行偏移张量（Row Offsets Tensor）的分布式寄存器布局施加了严格约束。

具体而言，假设将行偏移张量按每 **4 个连续元素** 划分为若干块（Chunk）：

1. **单线程连续寄存器映射**：布局必须将每个包含 4 个连续元素的块映射到**同一个线程内的 4 个连续寄存器**中。
2. **Warp 内广播一致**：这些 4 元素块必须在**同一个 Warp 的所有线程间广播（Broadcast）**，即同一 Warp 内的全部线程必须持有完全相同的数据。

这些约束源于 `async_gather` 与 `async_scatter` 底层使用的 PTX **`gather4`** 与 **`scatter4`** 指令。每一条指令都是 **Warp 级（Warp-Level）指令**，一次性向共享内存中加载或从共享内存中写出 **4 行连续排布的数据**。

### 合法布局示例与等价转置

例如，下面这个切片布局（`SliceLayout`）对任意大小的行偏移张量始终合法：

```python
gl.SliceLayout(
    dim=0,
    parent=gl.BlockedLayout(
        size_per_thread=[1, 4],
        threads_per_warp=[num_threads_per_warp, 1],
        warps_per_cta=[1, num_warps],
        order=[1, 0],
    ),
)
```

回顾 `02-layouts` 中的布局语义：上述父级 `BlockedLayout` 会将 `dim=1` 切分为每 4 个连续元素一组并映射到同一线程的 4 个连续寄存器，再沿着所有 Warp 切分 `dim=1`；而 `dim=0` 仅沿着一个 Warp 内的全部线程切分。当我们沿 `dim=0` 取 `SliceLayout` 时，同一 Warp 内的所有线程便会映射到相同的 4 个连续元素上。

需要注意的是，将父级 `BlockedLayout` 转置后沿 `dim=1` 切片，会得到**完全等价**的布局：

```python
gl.SliceLayout(
    dim=1,
    parent=gl.BlockedLayout(
        size_per_thread=[4, 1],
        threads_per_warp=[1, num_threads_per_warp],
        warps_per_cta=[num_warps, 1],
        order=[0, 1],
    ),
)
```

### 合法但低效的布局：跨 Warp 广播

上述切片布局并非唯一合法的行偏移布局。例如，给定形状为 `(BLOCK_X)` 的行偏移张量，以下布局同样满足合法性约束：

```python
gl.BlockedLayout(
    size_per_thread=[BLOCK_X],
    threads_per_warp=[num_threads_per_warp],
    warps_per_cta=[num_warps],
    order=[0],
)
```

该布局之所以合法，是因为全部元素都被连续映射到所有线程的寄存器中；但它的执行效率**较低**：由于所有 Warp 持有完全相同的数据，编译器只会选中 **Warp 0** 来发射全部指令。举例而言，当 `BLOCK_X = 256` 且 `num_warps = 4` 时：

- 采用跨 Warp 广播的 `BlockedLayout([BLOCK_X], ...)`：Warp 0 独自执行 $256 / 4 = 64$ 条 `gather4` 指令，而其余 3 个 Warp 完全空转；
- 采用前述 `SliceLayout`：工作量均匀分摊到全部 4 个 Warp 上，每个 Warp 仅需发射 $256 / 4 / 4 = 16$ 条 `gather4` 指令。

### 通用的线性布局（Linear Layout）判定准则

一般地，任意一维布局对于 `async_gather` / `async_scatter` 的行偏移张量合法，当且仅当其**线性布局（Linear Layout）**表示满足以下两条准则：

- **前 2 个寄存器基向量（Register Bases）必须为 `[1]` 和 `[2]`**；
- **所有通道基向量（Lane Bases）必须全为 `[0]`**。

### 使用 `to_linear_layout` 工具验证合法与非法布局

下面编写一个辅助函数，将任意 Gluon 布局转换为底层 `DistributedLinearLayout` 并打印三种典型布局的基向量结构，以直观验证上述准则：

```python
def to_linear_layout(layout, shape):
    context = ir.context()
    ir.load_dialects(context)
    builder = gluon_ir.GluonOpBuilder(context)
    return builder.to_linear_layout(layout._to_ir(builder), shape)


if __name__ == "__main__":
    num_threads_per_warp = 32
    num_warps = 4
    BLOCK_X = 256

    layout = gl.SliceLayout(
        dim=0,
        parent=gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[num_threads_per_warp, 1],
            warps_per_cta=[1, num_warps],
            order=[1, 0],
        ),
    )
    # DistributedLinearLayout(
    #     reg_bases=[[1], [2], [16], [32], [64], [128]],
    #     lane_bases=[[0], [0], [0], [0], [0]],
    #     warp_bases=[[4], [8]],
    #     block_bases=[],
    #     shape=[256]
    # )
    print(to_linear_layout(layout, [256]))

    layout = gl.BlockedLayout(
        size_per_thread=[BLOCK_X],
        threads_per_warp=[num_threads_per_warp],
        warps_per_cta=[num_warps],
        order=[0],
    )
    # DistributedLinearLayout(
    #     reg_bases=[[1], [2], [4], [8], [16], [32], [64], [128]],
    #     lane_bases=[[0], [0], [0], [0], [0]],
    #     warp_bases=[[0], [0]],
    #     block_bases=[],
    #     shape=[256]
    # )
    print(to_linear_layout(layout, [256]))

    # Notice how in the two layouts above, the first two register bases are
    # indeed [1] and [2], and all lane bases are [0]. The different is the
    # second layout's warp bases are all [0], which leads to inefficient code
    # generation for `async_gather` and `async_scatter`.

    # Here is an example of an invalid layout:
    layout = gl.BlockedLayout(
        size_per_thread=[4],
        threads_per_warp=[num_threads_per_warp],
        warps_per_cta=[num_warps],
        order=[0],
    )
    # DistributedLinearLayout(
    #     reg_bases=[[1], [2]],
    #     lane_bases=[[4], [8], [16], [32], [64]],
    #     warp_bases=[[128], [0]],
    #     block_bases=[],
    #     shape=[256]
    # )
    print(to_linear_layout(layout, [256]))

    # This layout is invalid because the lane bases are not all [0].
```

对比前两种布局的输出可见：二者的前两个 `reg_bases` 均为 `[1]` 和 `[2]`，且 5 个 `lane_bases` 全为 `[0]`；区别在于第二种布局的 `warp_bases` 全为 `[0]`，这会导致 `async_gather` 和 `async_scatter` 生成低效的单 Warp 串行发射代码。而第三种布局的 `lane_bases` 为 `[[4], [8], [16], [32], [64]]`，不全为 `[0]`，因此是非法布局。

---

## 硬件附加约束与基础 `async_gather` 内核

接下来通过编写简洁内核来演示 `async_gather` 与 `async_scatter` 的完整用法。除了“张量描述符必须为 2D 且块形状为 `[1, BLOCK_Y]`”这一基本要求外，二者还必须满足以下 **6 项附加硬件约束**：

1. **最小行数要求**：行偏移张量必须至少包含 **8 个元素**，即每次 `async_gather` 或 `async_scatter` 至少搬运 8 行。
2. **基于数据类型的最小列数要求**：列分块大小必须满足
   $$\text{BLOCK\_Y} \ge \left\lfloor\frac{32}{\text{tensor\_desc.dtype.primitive\_bitwidth}}\right\rfloor \times 8$$
   例如，对于 `float16` / `bfloat16` 张量描述符，必须有 $\text{BLOCK\_Y} \ge 16$。
3. **`y_offset` 的 16 字节对齐要求**：标量列偏移 `y_offset` 必须满足 **16 字节对齐**，即：
   $$\text{y\_offset} \bmod \left(\frac{16}{\text{tensor\_desc.dtype.primitive\_bitwidth} / 8}\right) = 0$$
   例如对于 `float16`，`y_offset` 必须是 8 的倍数。该条件由硬件在**运行时检查**；若 `y_offset` 未按 16 字节对齐，CUDA 驱动将触发 **非法指令错误（Illegal Instruction Error）**。
4. **行越界处理（Out-of-Bounds `x_offsets`）**：`x_offsets` 中的元素允许越界——在 `async_gather` 中，越界行将被加载为**全零**；在 `async_scatter` 中，越界行写入将被**自动忽略**。
5. **列越界处理（Out-of-Bounds `y_offset`）**：`y_offset` 允许越界——区间 `y_offset : y_offset + BLOCK_Y` 内超出张量列范围的元素在 `async_gather` 中会被加载为**零**，在 `async_scatter` 中写入时会被**自动忽略**。
6. **负偏移限制（Negative Offsets）**：`x_offsets` 中的元素与 `y_offset` **仅允许在 `async_gather` 中为负数**；如果向 `async_scatter` 传入负的行偏移或负的列偏移，CUDA 驱动将直接抛出 **非法指令错误（Illegal Instruction Error）**。

### `async_gather_kernel` 实现与单元测试

下面的内核计算 `out = tensor_desc[x_offsets, y_offset:y_offset + BLOCK_Y]`。注意宿主机侧在为共享内存描述符选择 `NVMMASharedLayout` 时，传入的形状是共享内存缓冲区的完整二维尺寸 `[BLOCK_X, BLOCK_Y]`，但创建 `TensorDescriptor` 时其 `block_shape` 仍必须保持为 `[1, BLOCK_Y]`：

```python
# The kernel computes `out = tensor_desc[x_offsets, y_offset:y_offset + BLOCK_Y]`.
@gluon.jit
def async_gather_kernel(out_ptr, out_stride_x, out_stride_y, tensor_desc, x_offsets_ptr, y_offset,
                        BLOCK_X: gl.constexpr):
    BLOCK_Y: gl.constexpr = tensor_desc.block_type.shape[1]

    # Load the offsets using a coalesced layout for efficient load vectorization.
    coalesced_1d_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    x_offsets = gl.load(x_offsets_ptr + gl.arange(0, BLOCK_X, coalesced_1d_layout))

    # Convert the offsets layout to a slice layout that satisfies the constraints for `async_gather`.
    offsets_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
    x_offsets = gl.convert_layout(x_offsets, offsets_layout)

    # `async_gather` loads the rows from a tensor descriptor and writes them into shared memory.
    # The layout of the shared memory descriptor must match the shared memory layout of the tensor descriptor.
    smem_dest = gl.allocate_shared_memory(tensor_desc.dtype, [BLOCK_X, BLOCK_Y], tensor_desc.layout)

    # `async_gather` is an asynchronous operation that uses an mbarrier to track its completion.
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    # Invoke `mbarrier.expect` on the mbarrier with the number of bytes to be loaded.
    mbarrier.expect(bar, BLOCK_X * tensor_desc.block_type.nbytes)

    # Issue the async gather and wait.
    tma.async_gather(tensor_desc, x_offsets, y_offset, barrier=bar, result=smem_dest)
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)

    # Write the result using a coalesced layout.
    coalesced_2d_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, gl.num_warps()], [1, 0])
    out = smem_dest.load(coalesced_2d_layout)

    indices_x = gl.arange(0, BLOCK_X, gl.SliceLayout(1, coalesced_2d_layout))[:, None] * out_stride_x
    indices_y = gl.arange(0, BLOCK_Y, gl.SliceLayout(0, coalesced_2d_layout))[None, :] * out_stride_y
    gl.store(out_ptr + indices_x + indices_y, out)


def async_gather(input, x_offsets, y_offset, BLOCK_X, BLOCK_Y):
    gl_dtype = getattr(gl, str(input.dtype).split('.')[1])
    # When picking the shared memory layout, we use the dimensions of the shared
    # memory descriptor, which will be [BLOCK_X, BLOCK_Y]. But the block shape of the
    # tensor descriptor must still be [1, BLOCK_Y] to be used with async gather.
    layout = gl.NVMMASharedLayout.get_default_for([BLOCK_X, BLOCK_Y], gl_dtype)
    tensor_desc = TensorDescriptor.from_tensor(input, [1, BLOCK_Y], layout)
    out = torch.empty((BLOCK_X, BLOCK_Y), dtype=input.dtype, device="cuda")
    async_gather_kernel[(1, )](out, *out.stride(), tensor_desc, x_offsets, y_offset, BLOCK_X)
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("BLOCK_X", [8, 128])
@pytest.mark.parametrize("BLOCK_Y", [16, 128])
@pytest.mark.parametrize("y_offset", [-16, 0, 48, 1000])
@pytest.mark.parametrize("X_MAX, Y_MAX", [(1024, 1024)])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_async_gather(BLOCK_X, BLOCK_Y, y_offset, dtype, X_MAX, Y_MAX, fresh_knobs):
    triton.knobs.compilation.instrumentation_mode = "iisan"
    torch.manual_seed(0)

    input = torch.randn((X_MAX, Y_MAX), dtype=dtype, device="cuda")
    # Span row offsets from negative to out-of-bounds to test the masked load behavior.
    x_offsets = torch.linspace(-X_MAX, 2 * X_MAX, BLOCK_X, dtype=torch.int32, device="cuda")
    # Randomly shuffle the row offsets.
    x_offsets = x_offsets[torch.randperm(BLOCK_X, device="cuda")]

    out = async_gather(input, x_offsets, y_offset, BLOCK_X, BLOCK_Y)

    # Mask out-of-bounds and negative row offsets.
    x_offsets = torch.where(x_offsets >= X_MAX, -1, x_offsets)
    mask = (x_offsets >= 0).unsqueeze(1)

    # Mask out-of-bounds and negative column offsets by padding with zeros.
    y_lo, y_hi = max(0, y_offset), min(y_offset + BLOCK_Y, Y_MAX)
    ref = input[x_offsets, y_lo:y_hi] * mask
    lo_zeros = torch.zeros(BLOCK_X, y_lo - y_offset, dtype=dtype, device="cuda")
    hi_zeros = torch.zeros(BLOCK_X, y_offset + BLOCK_Y - y_hi, dtype=dtype, device="cuda")
    ref = torch.cat((lo_zeros, ref, hi_zeros), dim=1)

    torch.testing.assert_close(out, ref, atol=0, rtol=0)
```

### 运行时非法指令（Illegal Instruction）与 `cuda-gdb` 调试指南

无论是 `async_gather` 还是 `async_scatter`，只要 `y_offset` 未按 16 字节对齐，或者向 `async_scatter` 传入了负的行/列偏移，CUDA 驱动都会触发非法指令错误。由于非法指令会破坏当前 Python 进程的 CUDA 上下文（CUDA Context）导致后续代码无法继续运行，下面使用命令行参数对其进行隔离测试：

```python
if __name__ == "__main__":
    # Note that any illegal instruction errors will corrupt the CUDA context in current Python
    # process, which prevents executing any other code. Guard each of these examples with a
    # flag so that only 1 is executed at a time.
    if len(sys.argv) > 1 and sys.argv[1] == "test_illegal_gather":
        try:
            # y_offset=2 is not 16-byte aligned for bfloat16
            test_async_gather(BLOCK_X=128, BLOCK_Y=128, y_offset=2, dtype=torch.bfloat16)
        except RuntimeError as e:
            assert "an illegal instruction was encountered" in str(e)
            raise
```

非法指令错误往往令人头疼——它们通常由某条指令在运行时违反硬件不变量（Runtime Invariants）引发。要精确定位是哪一行源码触发了错误，可以在 **`cuda-gdb`** 调试器中运行程序：

```bash
cuda-gdb --args python python/tutorials/gluon/09-tma-gather-scatter.py test_illegal_gather
```

输入 `r` 启动程序后，调试器会直接中断在触发非法指令异常的准确指令和源代码行：

```text
CUDA Exception: Warp Illegal Instruction
The exception was triggered at PC 0x628fbe590  async_gather_kernel  (09-tma-gather-scatter.py:245)

Thread 1 "python" received signal CUDA_EXCEPTION_4, Warp Illegal Instruction.
[Switching focus to CUDA kernel 0, grid 9, block (0,0,0), thread (96,0,0), device 0, sm 148, warp 0, lane 0]
0x0000000628fbe700 in async_gather_kernel<<<(1,1,1),(128,1,1)>>> () at /root/code/triton/python/tutorials/gluon/09-tma-gather-scatter.py:245
245         tma.async_gather(tensor_desc, x_offsets, y_offset, barrier=bar, result=smem_dest)
```

---

## 基础 `async_scatter` 内核与单元测试

下面的内核实现 `tensor_desc[x_offsets, y_offset:y_offset + BLOCK_Y] = src`。请特别注意共享内存访问代理的切换流程：

1. 通过通用代理（Generic Proxy）调用 `smem_src.store(src)` 将寄存器数据写入共享内存；
2. 插入 `fence_async_shared()`，确保通用代理的共享内存写操作对随后的异步代理可见（回顾 `04-tma` 中的内存一致性模型）；
3. 通过异步代理发射 `tma.async_scatter(tensor_desc, x_offsets, y_offset, smem_src)`；
4. 调用 `tma.store_wait(0, deps=[smem_src])` 等待异步写出完成，防止共享内存提前被释放或覆写。

```python
# This kernel computes `tensor_desc[x_offsets, y_offset:y_offset + BLOCK_Y] = src`.


@gluon.jit
def async_scatter_kernel(tensor_desc, x_offsets_ptr, y_offset, src_ptr, src_stride_x, src_stride_y,
                         BLOCK_X: gl.constexpr):
    BLOCK_Y: gl.constexpr = tensor_desc.block_type.shape[1]

    # Load the source using a coalesced layout for efficient load vectorization.
    coalesced_2d_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, gl.num_warps()], [1, 0])
    indices_x = gl.arange(0, BLOCK_X, gl.SliceLayout(1, coalesced_2d_layout))[:, None] * src_stride_x
    indices_y = gl.arange(0, BLOCK_Y, gl.SliceLayout(0, coalesced_2d_layout))[None, :] * src_stride_y
    src = gl.load(src_ptr + indices_x + indices_y)

    # Load the offsets using a coalesced layout for efficient load vectorization.
    coalesced_1d_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    x_offsets = gl.load(x_offsets_ptr + gl.arange(0, BLOCK_X, coalesced_1d_layout))

    # Convert the offsets layout to a slice layout that satisfies the constraints for `async_scatter`.
    offsets_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
    x_offsets = gl.convert_layout(x_offsets, offsets_layout)

    # `async_scatter` stores the rows to a tensor descriptor from shared memory.
    smem_src = gl.allocate_shared_memory(tensor_desc.dtype, [BLOCK_X, BLOCK_Y], tensor_desc.layout)
    smem_src.store(src)
    # An async fence is required between the store to shared memory and the async scatter.
    # Recall from `04-tma` that a fence is needed when using different proxies to access shared
    # memory (generic proxy for the store, and async proxy for the `async_scatter`).
    fence_async_shared()
    tma.async_scatter(tensor_desc, x_offsets, y_offset, smem_src)
    # Wait for the completion of the async scatter using `store_wait`.
    tma.store_wait(0, deps=[smem_src])


def async_scatter(input, x_offsets, y_offset, src, BLOCK_X, BLOCK_Y):
    gl_dtype = getattr(gl, str(input.dtype).split('.')[1])
    # When picking the shared memory layout, we use the dimensions of the shared
    # memory descriptor, which will be [BLOCK_X, BLOCK_Y]. But the block shape of the
    # tensor descriptor must still be [1, BLOCK_Y] to be used with async scatter.
    layout = gl.NVMMASharedLayout.get_default_for([BLOCK_X, BLOCK_Y], gl_dtype)
    tensor_desc = TensorDescriptor.from_tensor(input, [1, BLOCK_Y], layout)
    async_scatter_kernel[(1, )](tensor_desc, x_offsets, y_offset, src, *src.stride(), BLOCK_X)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("BLOCK_X", [8, 128])
@pytest.mark.parametrize("BLOCK_Y", [16, 128])
@pytest.mark.parametrize("y_offset", [0, 48, 1000])
@pytest.mark.parametrize("X_MAX, Y_MAX", [(1024, 1024)])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_async_scatter(BLOCK_X, BLOCK_Y, y_offset, dtype, X_MAX, Y_MAX, fresh_knobs):
    triton.knobs.compilation.instrumentation_mode = "iisan"
    torch.manual_seed(0)

    input = torch.randn((X_MAX, Y_MAX), dtype=dtype, device="cuda")
    input_ref = input.clone()

    # Span row offsets from 0 to out-of-bounds to test the masked store behavior.
    x_offsets = torch.linspace(0, 2 * X_MAX, BLOCK_X, dtype=torch.int32, device="cuda")
    # Randomly shuffle the row offsets.
    x_offsets = x_offsets[torch.randperm(BLOCK_X, device="cuda")]

    src = torch.randn((BLOCK_X, BLOCK_Y), dtype=dtype, device="cuda")
    async_scatter(input, x_offsets, y_offset, src, BLOCK_X, BLOCK_Y)

    # Mask out-of-bounds row offsets.
    mask = x_offsets < X_MAX
    x_offsets = x_offsets[mask]
    src = src[mask]

    # Mask out-of-bounds column offsets.
    y_hi = min(y_offset + BLOCK_Y, Y_MAX)

    input_ref[x_offsets, y_offset:y_hi] = src[:, :y_hi - y_offset]
    torch.testing.assert_close(input, input_ref, atol=0, rtol=0)
```

---

## 流水线化融合 Gather / Scatter 的持久化矩阵乘法

与常规 `async_load` 和 `async_store` 一样，`async_gather` 和 `async_scatter` 也可以深度融入计算流水线。为了展示这一能力，下面实现一个沿 $M$ 维融合输入 Gather 与输出 Scatter 的矩阵乘法内核：

```python
out[out_scatter_indx, :] = X[X_gather_indx, :] @ W
```

回顾 `06-tcgen05-mma` 与 `07-persistence` 中的持久化 `tcgen05_mma` 矩阵乘法框架。本示例实现了两层异步重叠：

1. 将包含 `async_gather`（加载 $X$）和 `async_load`（加载 $W$）的 TMA 数据加载与 `tcgen05_mma` 矩阵计算在 $K$ 维内循环上多缓冲流水线化；
2. 将 Epilogue 阶段的 `async_scatter`（写回 `out`）与持久化外循环（跨 Tile 迭代）重叠执行。

在这个融合 Gather/Scatter 的分块矩阵乘法内核中，对于每一个输出 Tile，我们通过 `gl.load` 加载输入张量 $X$ 的 $M$ 维行偏移（以及输出张量 `out` 的 $M$ 维行偏移，注：原注释处简写为“$X$ 的 $M$ 维偏移与 $W$ 的 $N$ 维偏移”，实际代码中 $W$ 直接使用常规 `async_load`，而 Epilogue 通过 `gl.load` 提前加载 `out_scatter_indx`），并将其调度到足够早的位置以充分掩盖全局显存加载的延迟。

### 流水线辅助函数与持久化内核源码

```python
@gluon.jit
def issue_loads(producer, X_desc, W_desc, X_gather_indx_ptr, off_m, off_n, k, bars, x_bufs, w_bufs,
                BLOCK_M: gl.constexpr, num_buffers: gl.constexpr, pred=True):
    # Load the M dimension offsets for the X tensor tile. We expect the load to be small
    # enough (no more than 128 elements) that we don't need to use a coalesced layout. Load directly into the layout
    # required by `async_gather` to avoid the layout conversion.
    gather_indx_layout: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
    offs_x_m = gl.load(X_gather_indx_ptr + off_m + gl.arange(0, BLOCK_M, gather_indx_layout))

    index = producer % num_buffers
    producer += 1
    bar = bars.index(index)

    # The W tensor tile is loaded using a regular `async_load`.
    mbarrier.expect(bar, W_desc.block_type.nbytes + BLOCK_M * X_desc.block_type.nbytes)
    tma.async_gather(X_desc, offs_x_m, k, bar, x_bufs.index(index), pred)
    tma.async_load(W_desc, [k, off_n], bar, w_bufs.index(index), pred)
    return producer


@gluon.jit
def issue_mma(consumer, mma, bars, x_bufs, w_bufs, num_buffers: gl.constexpr):
    index = consumer % num_buffers
    b_index = consumer % num_buffers
    phase = consumer // num_buffers & 1
    consumer += 1
    mbarrier.wait(bars.index(index), phase)
    mma = mma.wait_num_outstanding(0)
    mma = mma.issue_async_mma(x_bufs.index(index), w_bufs.index(b_index))
    return consumer, mma


@gluon.jit
def matmul_fused_gather_scatter_kernel(X_desc, W_desc, out_desc, X_gather_indx_ptr, out_scatter_indx_ptr,
                                       BLOCK_M: gl.constexpr, SchedulerImpl: gl.constexpr, num_buffers: gl.constexpr):
    BLOCK_N: gl.constexpr = W_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = W_desc.block_type.shape[0]
    dtype: gl.constexpr = X_desc.dtype
    M = X_desc.shape[0]
    N = W_desc.shape[1]
    K = X_desc.shape[1]

    # Allocate shared memory for the input tiles.
    x_bufs = gl.allocate_shared_memory(dtype, [num_buffers, BLOCK_M, BLOCK_K], X_desc.layout)
    w_bufs = gl.allocate_shared_memory(dtype, [num_buffers, BLOCK_K, BLOCK_N], W_desc.layout)

    # Allocate shared memory for the output tile.
    out_smem = gl.allocate_shared_memory(dtype, [BLOCK_M, BLOCK_N], out_desc.layout)

    # Initialize barriers for multibuffering the loads.
    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    producer = 0
    consumer = 0

    mma = t7.MMAv5.initialize(dtype, BLOCK_M, BLOCK_N, gl.num_warps())
    scheduler = SchedulerImpl.initialize(M, N, BLOCK_M, BLOCK_N)
    num_tiles = scheduler.get_num_tiles()

    # Peeled inner loop prologue.
    idx = 0
    pid_m, pid_n = scheduler.get_tile(idx)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
        producer = issue_loads(producer, X_desc, W_desc, X_gather_indx_ptr, off_m, off_n, ki, bars, x_bufs, w_bufs,
                               BLOCK_M, num_buffers)
    k = BLOCK_K * (num_buffers - 2)
    producer = issue_loads(producer, X_desc, W_desc, X_gather_indx_ptr, off_m, off_n, k, bars, x_bufs, w_bufs, BLOCK_M,
                           num_buffers)

    for _ in range(num_tiles):
        consumer, mma = issue_mma(consumer, mma, bars, x_bufs, w_bufs, num_buffers)
        for k in range(BLOCK_K * (num_buffers - 1), K, BLOCK_K):
            producer = issue_loads(producer, X_desc, W_desc, X_gather_indx_ptr, off_m, off_n, k, bars, x_bufs, w_bufs,
                                   BLOCK_M, num_buffers)
            consumer, mma = issue_mma(consumer, mma, bars, x_bufs, w_bufs, num_buffers)

        epilogue_off_m = off_m
        epilogue_off_n = off_n

        # Load the M dimension offsets for the output tile. We expect the load to be small
        # enough (no more than 128 elements) that we don't need to use a coalesced layout.
        # Load directly into the layout required by `async_scatter` to avoid the layout conversion.
        scatter_indx_layout: gl.constexpr = gl.SliceLayout(
            0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
        out_offs_m = gl.load(out_scatter_indx_ptr + epilogue_off_m + gl.arange(0, BLOCK_M, scatter_indx_layout))

        # Peel the next prologue and fuse it with the pipeline drain loop.
        idx += 1
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N

        # Predicate the peeled prologue instead of using a conditional.
        pred = idx < num_tiles
        for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
            producer = issue_loads(producer, X_desc, W_desc, X_gather_indx_ptr, off_m, off_n, ki, bars, x_bufs, w_bufs,
                                   BLOCK_M, num_buffers, pred)
            consumer, mma = issue_mma(consumer, mma, bars, x_bufs, w_bufs, num_buffers)
        k = BLOCK_K * (num_buffers - 2)
        producer = issue_loads(producer, X_desc, W_desc, X_gather_indx_ptr, off_m, off_n, k, bars, x_bufs, w_bufs,
                               BLOCK_M, num_buffers)

        mma = mma.wait_num_outstanding(0)
        out, mma = mma.take_result()
        out = out.to(dtype)
        # Pipeline the async scatter by waiting for the previous scatter to complete.
        tma.store_wait(pendings=0, deps=[out_smem])
        out_smem.store(out)
        fence_async_shared()
        tma.async_scatter(out_desc, out_offs_m, epilogue_off_n, out_smem)
    # Wait for the last async scatter to complete.
    tma.store_wait(pendings=0, deps=[out_smem])
```

### 实现路线对比与 Warp Specialization 工程提示

本教程为分块尺寸与加载缓冲区数量选取了合理的默认参数；进一步的性能调优留作读者练习，本节的核心目标是清晰演示 `async_gather` 与 `async_scatter` 的端到端集成。

如果不使用 TMA Gather/Scatter，实现融合 Gather/Scatter 的矩阵乘法只有另一种替代方案：使用 `async_copy`（回顾 `03-async-copy`）或常规 `gl.load` 从全局显存读取输入，并在 Epilogue 中使用 `gl.store` 写回输出张量。尽管这些指令提供了更灵活的索引方式，但它们的性能远低于 TMA 及其原生的 `async_gather` 和 `async_scatter`。

**关于 Warp Specialization 的额外提示**：`async_gather` 与 `async_scatter` 当然也可以用于 Warp-Specialized 内核中。但务必注意——由于行偏移是一个分布式张量（且 `gather4` / `scatter4` 每次仅处理 4 行），你可能需要为 **Load 分区**和 **Epilogue 分区**分配 **超过 1 个 Warp** 来提高指令发射吞吐量（Instruction Issue Throughput），尤其是处于关键路径（Critical Path）上的 Load 分区。

### 宿主机启动器与正确性测试

```python
def matmul_fused_gather_scatter(X, X_gather_indx, W, out_scatter_indx, BLOCK_M=128, BLOCK_N=128, BLOCK_K=64,
                                GROUP_SIZE_M=8, num_buffers=3):
    M = X.shape[0]
    N = W.shape[1]
    out = torch.empty((M, N), dtype=X.dtype, device="cuda")

    # Convert torch dtype to gluon dtype.
    dtype = getattr(gl, str(X.dtype).split('.')[1])
    # Setup descriptors for inputs and outputs.
    X_desc_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], dtype)
    W_desc_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], dtype)
    out_desc_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], dtype)

    X_desc = TensorDescriptor.from_tensor(X, [1, BLOCK_K], X_desc_layout)
    W_desc = TensorDescriptor.from_tensor(W, [BLOCK_K, BLOCK_N], W_desc_layout)
    out_desc = TensorDescriptor.from_tensor(out, [1, BLOCK_N], out_desc_layout)

    # Persistent kernel grid.
    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_pid = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_sms, num_pid), )
    SchedulerImpl = t7.GroupedPersistentTileScheduler(GROUP_SIZE_M)
    matmul_fused_gather_scatter_kernel[grid](X_desc, W_desc, out_desc, X_gather_indx, out_scatter_indx, BLOCK_M,
                                             SchedulerImpl, num_buffers)
    return out


@pytest.mark.parametrize("M, N, K", [(1024, 1024, 2048), (4096, 4096, 4096)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N", [(128, 128), (128, 64)])
@pytest.mark.parametrize("BLOCK_K, num_buffers", [(128, 2), (64, 3)])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_matmul_fused_gather_scatter(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers):
    torch.manual_seed(0)

    # Randomize the gather indices.
    X_gather_indx = torch.arange(0, M, dtype=torch.int32, device="cuda")
    shfl = torch.randperm(M, device="cuda")
    X_gather_indx = X_gather_indx[shfl]

    # Randomize the scatter indices.
    out_scatter_indx = torch.arange(0, M, dtype=torch.int32, device="cuda")
    shfl = torch.randperm(M, device="cuda")
    out_scatter_indx = out_scatter_indx[shfl]

    X = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    W = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
    out = matmul_fused_gather_scatter(X, X_gather_indx, W, out_scatter_indx, BLOCK_M, BLOCK_N, BLOCK_K,
                                      num_buffers=num_buffers)

    out_ref = torch.empty_like(out)
    out_ref[out_scatter_indx, :] = X[X_gather_indx, :] @ W
    torch.testing.assert_close(out, out_ref, atol=1e-3, rtol=1e-3)
```

---

## 本节核心总结与工程权衡

本教程的核心目标是掌握 `async_gather` 与 `async_scatter` 的正确使用方式。这两条指令在**块级 DMA（如 `async_load` / `async_store`）**与**常规全局访存（`gl.load` / `gl.store`）**之间架起了一座理想的中间桥梁：既允许按索引访问彼此不连续的行/列切片（原注：在行主序 2D 描述符下实际为独立索引行，配合标量列偏移切片），又能保留 TMA 引擎的高吞吐与硬件自动 Swizzle 优势。

在工程实践与内核选型时，请牢记以下两点权衡：

- **对比常规全局访存**：在适用场景下，`async_gather` 与 `async_scatter` 通常显著快于 `gl.load` 与 `gl.store`，但这并非绝对；此外，TMA 指令必须经由共享内存（Shared Memory）中转，会占用片上 SMEM 容量。
- **对比块级 TMA**：极少数特殊访存模式下，使用 `async_gather` / `async_scatter` 甚至可能快于块级 DMA 指令（`async_load` / `async_store`），但这类情况较为罕见。

总体而言，在为 Blackwell 架构编写涉及间接行索引、稀疏路由或分块重排的高性能内核时，应将 TMA Gather/Scatter 纳入核心候选方案，并通过实测基准来确定最优实现路径。
