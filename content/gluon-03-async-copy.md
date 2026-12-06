现代 GPU 为高延迟访存操作（例如全局内存的读取与写入）提供了专用的异步硬件指令。通过异步执行机制，我们可以将内存搬运事务与计算指令重叠执行，这一核心优化技术称为**流水线化（Pipelining）**。

由于异步访存指令因 GPU 厂商与微架构而异，本教程聚焦于 **NVIDIA GPU（Ampere 及更新架构）**。在 NVIDIA GPU 上，异步拷贝指令（`cp.async`）直接在**全局内存（Global Memory）**与**共享内存（Shared Memory）**之间搬运数据；这与 `gl.load` 和 `gl.store` 截然不同——后者直接将数据写入或读出**寄存器堆（Register File）**。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/03-async-copy.py`，完整保留 100% 官方可运行 Python/Gluon 代码，并对全部文档字符串、正文讲解与源码注释进行逐段中文精译与结构化整理。

---

## 环境导入与 Ampere+ 架构检查

我们首先导入 `pytest`、`torch`、`triton` 与 Gluon 语言模块，并从 `triton.experimental.gluon.language.nvidia.ampere` 导入异步拷贝原语模块 `async_copy as cp`（对应底层的全局到共享内存异步拷贝指令 `async_copy_global_to_shared` / PTX `cp.async`）。随后定义辅助函数 `is_ampere_or_newer()` 以确保当前运行环境为 CUDA 后端且计算能力主版本号不低于 8（即 SM80+，Ampere / Ada / Hopper / Blackwell 架构）。

```python
import pytest
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp


def is_ampere_or_newer():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] >= 8


if __name__ == "__main__" and not is_ampere_or_newer():
    raise RuntimeError("This tutorial requires Ampere or newer NVIDIA GPU")
```

### 核心模块与原语速查

| 代码符号 | 底层硬件映射与语义说明 |
| :--- | :--- |
| `from ...nvidia.ampere import async_copy as cp` | 引入 NVIDIA Ampere+ 异步拷贝方言模块，封装全局内存到共享内存的异步拷贝原语（对应 IR 层的 `async_copy_global_to_shared` 与 PTX 层的 `cp.async` 指令族）。 |
| `cp.async_load(smem, ptr, mask=...)` | 异步发射全局内存到共享内存描述符 `smem` 的数据拷贝，数据直接进入 SMEM 而不经过寄存器堆。 |
| `cp.commit_group()` | 将此前已发射但尚未提交的所有 `cp.async` 拷贝打包为一个异步提交组（Commit Group），压入硬件跟踪队列。 |
| `cp.wait_group(N)` | 阻塞当前线程，直到未完成（Pending）的异步提交组数量降至不超过 `N` 个，从而保证更早提交的数据已在共享内存中可见。 |
| `is_ampere_or_newer()` | 校验当前活跃 Triton 目标为 `"cuda"` 且 GPU Compute Capability 主版本 $\ge 8$（Ampere SM80 及以上）。 |

---

## 一维异步拷贝入门：`memcpy_1d_cpasync_kernel`

我们先用 `cp.async` 重新实现一维内存拷贝（1D `memcpy`），以演示异步拷贝的基本用法。

在 Gluon 中，**共享内存（Shared Memory）**通过**描述符类型（Descriptor Type）**表示。与寄存器中的张量一样，共享内存同样具有显式的**布局（Layout）**。选择共享内存布局的主要目的是在读写共享内存时减少 **Bank 冲突（Bank Conflicts）**，同时也可能需要满足特定硬件指令对共享内存布局的约束。

```python
@gluon.jit
def memcpy_1d_cpasync_kernel(in_ptr, out_ptr, xnumel, XBLOCK: gl.constexpr):
    pid = gl.program_id(0)

    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    offsets = pid * XBLOCK + gl.arange(0, XBLOCK, layout=layout)
    mask = offsets < xnumel

    # For 1D tensor, pick a simple layout.
    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
    smem = gl.allocate_shared_memory(gl.float32, [XBLOCK], layout=smem_layout)

    # Issue the async copy.
    cp.async_load(smem, in_ptr + offsets, mask=mask)
    # `commit_group` puts all previously issued async copies into a group.
    cp.commit_group()

    # Wait until the number of pending groups reaches 0. Then we can retrieve
    # the data from shared memory.
    cp.wait_group(0)

    value = smem.load(layout)
    gl.store(out_ptr + offsets, value, mask=mask)


def memcpy_1d_cpasync(input, output, XBLOCK=8192, num_warps=4):
    grid = (triton.cdiv(input.numel(), XBLOCK), )
    memcpy_1d_cpasync_kernel[grid](input, output, input.numel(), XBLOCK, num_warps=num_warps)


@pytest.mark.parametrize("xnumel, XBLOCK", [(200, 128), (1000, 256)])
@pytest.mark.skipif(not is_ampere_or_newer(), reason="Requires Ampere or newer")
def test_memcpy_1d_cpasync(xnumel, XBLOCK):
    input = torch.randn(xnumel, device="cuda")
    output = torch.empty_like(input)
    memcpy_1d_cpasync(input, output, XBLOCK)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

### 逐段注释精译

| 代码片段 | 原文注释中文精译与要点说明 |
| :--- | :--- |
| `layout = gl.BlockedLayout([1], [32], [4], [0])` | 一维寄存器布局：每线程每分块 1 个元素、每 Warp 32 个线程、每 CTA 4 个 Warp（共 128 线程），维度顺序为 `[0]`。 |
| `smem_layout = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])` | 对于一维张量，选用最简单的无 Swizzle 线性共享内存布局（`vec=1, per_phase=1, max_phase=1`）。 |
| `smem = gl.allocate_shared_memory(gl.float32, [XBLOCK], layout=smem_layout)` | 分配形状为 `[XBLOCK]`、元素类型为 `float32`、采用 `smem_layout` 的共享内存描述符。 |
| `cp.async_load(smem, in_ptr + offsets, mask=mask)` | 发射异步拷贝指令，将全局内存数据搬运至 `smem`，越界位置由 `mask` 保护。 |
| `cp.commit_group()` | `commit_group` 将此前所有已发射的异步拷贝归入同一个提交组。 |
| `cp.wait_group(0)` | 等待直到挂起（Pending）的提交组数量降至 `0`，随后即可安全地从共享内存中取回数据。 |
| `value = smem.load(layout)` | 按照指定的寄存器布局 `layout` 将共享内存中的数据加载到寄存器堆中，再经 `gl.store` 写回全局内存。 |

---

## 基准内核：同步二维逐元素加法（`elementwise_add_kernel`）

从上面的 1D 例子可以看出：只要我们先发射异步拷贝，并在等待其完成之前执行计算，就可以实现异步拷贝与计算的重叠执行。下面我们通过一个**二维逐元素加法（Elementwise Addition）**内核来系统探索软件流水线。

首先，我们编写一个同步基准内核：让每个 Program（线程块 / CTA）负责处理 `XBLOCK` 整行数据，在内层循环中沿列方向每次推进一个 `YBLOCK` 分块。为简化说明，这里假设所有输入输出张量具有相同的全局内存布局。

```python
@gluon.jit
def elementwise_add_kernel(  #
        a_ptr, b_ptr, c_ptr, xnumel, ynumel,  #
        xstride_a, ystride_a, xstride_b, ystride_b, xstride_c, ystride_c,  #
        XBLOCK: gl.constexpr, YBLOCK: gl.constexpr,  #
):
    pid = gl.program_id(0)

    # Compute the offset to the row this program will process.
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    xoffs = pid * XBLOCK + gl.arange(0, XBLOCK, gl.SliceLayout(1, layout))

    a_ptrs = a_ptr + xstride_a * xoffs[:, None]
    b_ptrs = b_ptr + xstride_b * xoffs[:, None]
    c_ptrs = c_ptr + xstride_c * xoffs[:, None]

    for yoff in range(0, ynumel, YBLOCK):
        # Offset to the column block.
        yoffs = yoff + gl.arange(0, YBLOCK, gl.SliceLayout(0, layout))
        mask = (xoffs < xnumel)[:, None] & (yoffs < ynumel)[None, :]

        a_val = gl.load(a_ptrs + ystride_a * yoffs[None, :], mask=mask)
        b_val = gl.load(b_ptrs + ystride_b * yoffs[None, :], mask=mask)

        c_val = a_val + b_val

        gl.store(c_ptrs + ystride_c * yoffs[None, :], c_val, mask=mask)


def elementwise_add(A, B, C, XBLOCK=32, YBLOCK=64):
    assert A.shape == B.shape == C.shape
    xnumel, ynumel = A.shape
    grid = (triton.cdiv(xnumel, XBLOCK), )
    return elementwise_add_kernel[grid](
        A, B, C, xnumel, ynumel,  #
        *A.stride(), *B.stride(), *C.stride(),  #
        XBLOCK, YBLOCK)


@pytest.mark.parametrize("xnumel, ynumel", [(1000, 2000)])
@pytest.mark.parametrize("XBLOCK, YBLOCK", [(32, 32), (128, 128)])
def test_elementwise_add(xnumel, ynumel, XBLOCK, YBLOCK):
    a = torch.randn(xnumel, ynumel, device="cuda")
    b = torch.randn(xnumel, ynumel, device="cuda")
    c = torch.empty_like(a, device="cuda")
    elementwise_add(a, b, c, XBLOCK, YBLOCK)
    torch.testing.assert_close(a + b, c, atol=0, rtol=0)
```

### 逐段注释精译

| 代码片段 | 原文注释中文精译与要点说明 |
| :--- | :--- |
| `layout = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])` | 二维寄存器分块布局：Warp 内 32 个线程与 CTA 内 4 个 Warp 全部沿第 1 维（列方向 `y`）排布，`order=[1, 0]` 表示列维为最内层连续维度，保证合并访存。 |
| `xoffs = pid * XBLOCK + gl.arange(0, XBLOCK, gl.SliceLayout(1, layout))` | 计算当前 Program 将要处理的行偏移量；`gl.SliceLayout(1, layout)` 沿第 1 维切片，使一维行偏移张量能够合法广播至二维 `layout`。 |
| `yoffs = yoff + gl.arange(0, YBLOCK, gl.SliceLayout(0, layout))` | 计算当前内层循环迭代所对应的列分块偏移量；`gl.SliceLayout(0, layout)` 沿第 0 维切片，与 `xoffs[:, None]` 共同构造二维索引与掩码。 |

---

## 非流水线化异步拷贝版本与共享内存 Bank 分析

接下来，我们将上述内核改写为**不使用流水线的异步拷贝版本（Non-Pipelined `cp.async`）**。这一步过渡将使我们更清晰地看出后续应如何对内层循环实施流水线重构。同时，我们将共享内存布局 `smem_layout` 参数化，以便观察共享内存布局对性能的影响。

```python
@gluon.jit
def elementwise_add_cpasync_kernel(  #
        a_ptr, b_ptr, c_ptr, xnumel, ynumel,  #
        xstride_a, ystride_a, xstride_b, ystride_b, xstride_c, ystride_c,  #
        XBLOCK: gl.constexpr, YBLOCK: gl.constexpr,  #
        smem_layout: gl.constexpr,  #
):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    xoffs = pid * XBLOCK + gl.arange(0, XBLOCK, gl.SliceLayout(1, layout))
    a_ptrs = a_ptr + xstride_a * xoffs[:, None]
    b_ptrs = b_ptr + xstride_b * xoffs[:, None]
    c_ptrs = c_ptr + xstride_c * xoffs[:, None]

    # New: declare shared memory for the A tile and B tile.
    dtype: gl.constexpr = a_ptr.dtype.element_ty
    a_smem = gl.allocate_shared_memory(dtype, [XBLOCK, YBLOCK], layout=smem_layout)
    b_smem = gl.allocate_shared_memory(dtype, [XBLOCK, YBLOCK], layout=smem_layout)

    for yoff in range(0, ynumel, YBLOCK):
        yoffs = yoff + gl.arange(0, YBLOCK, gl.SliceLayout(0, layout))
        mask = (xoffs < xnumel)[:, None] & (yoffs < ynumel)[None, :]

        # Issue loads for both A and B tiles.
        cp.async_load(a_smem, a_ptrs + ystride_a * yoffs[None, :], mask=mask)
        cp.async_load(b_smem, b_ptrs + ystride_b * yoffs[None, :], mask=mask)
        # Commit both loads to the same group.
        cp.commit_group()
        # Wait until both loads are complete!
        cp.wait_group(0)

        a_val = a_smem.load(layout)
        b_val = b_smem.load(layout)

        c_val = a_val + b_val

        gl.store(c_ptrs + ystride_c * yoffs[None, :], c_val, mask=mask)


def elementwise_add_cpasync(A, B, C, smem_layout, XBLOCK=32, YBLOCK=64):
    assert A.shape == B.shape == C.shape
    xnumel, ynumel = A.shape
    grid = (triton.cdiv(xnumel, XBLOCK), )
    return elementwise_add_cpasync_kernel[grid](
        A, B, C, xnumel, ynumel,  #
        *A.stride(), *B.stride(), *C.stride(),  #
        XBLOCK, YBLOCK, smem_layout)


@pytest.mark.parametrize("xnumel, ynumel", [(1000, 2000)])
@pytest.mark.parametrize("XBLOCK, YBLOCK", [(32, 32), (128, 128)])
@pytest.mark.skipif(not is_ampere_or_newer(), reason="Requires Ampere or newer")
def test_elementwise_add_cpasync(xnumel, ynumel, XBLOCK, YBLOCK):
    a = torch.randn(xnumel, ynumel, device="cuda")
    b = torch.randn(xnumel, ynumel, device="cuda")
    c = torch.empty_like(a, device="cuda")
    smem_layout = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    elementwise_add_cpasync(a, b, c, smem_layout, XBLOCK, YBLOCK)
    torch.testing.assert_close(a + b, c, atol=0, rtol=0)


def get_throughput(ms, C):
    # Because this kernel is memory-bound, we will measure bandwidth.
    tbytes = (3 * C.numel() * C.element_size() >> 30) / 1024
    return tbytes / (ms * 1e-3)


if __name__ == "__main__":
    print("Benchmarking elementwise_add")
    print("============================")
    xnumel, ynumel = 32 * 1024, 32 * 1024
    A = torch.randn(xnumel, ynumel, device="cuda")
    B = torch.randn(xnumel, ynumel, device="cuda")
    C = torch.empty_like(A, device="cuda")

    ms = triton.testing.do_bench(lambda: elementwise_add(A, B, C))
    print(f"elementwise_add: {get_throughput(ms, C):.2f} TB/s")

    smem_layout = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    ms = triton.testing.do_bench(lambda: elementwise_add_cpasync(A, B, C, smem_layout))
    print(f"elementwise_add_cpasync: {get_throughput(ms, C):.2f} TB/s")
```

### 基准测试结果与共享内存 Bank 原理译注

官方基准测试输出（在 $32768 \times 32768$ `float32` 矩阵上，共读写 $3 \times 4\text{ GiB} = 12\text{ GiB}$ 有效流量）：

```text
elementwise_add: 1.48 TB/s
elementwise_add_cpasync: 3.97 TB/s
```

令人惊讶的是，即便尚未启用流水线，`cp.async` 版本就已经显著快于同步基准版本（$1.48\text{ TB/s} \to 3.97\text{ TB/s}$）。注意这里我们选用了一个**未 Swizzle（Non-Swizzled）**的共享内存布局 `SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])`。

关于共享内存 Bank 的硬件组织方式，原教程给出如下核心说明：
- 共享内存按 **32 个独立 Bank** 组织，连续的 32-bit（4 字节）元素依次存放在不同的 Bank 中（循环映射至 0～31 号 Bank）。
- 在较新的 GPU 上，Bank 具备双端口（Dual-Ported）能力，允许每个时钟周期为单个 Warp 服务两次 32-bit 访问请求；一旦同一 Bank 在单周期内收到的并发请求超出该上限，就会触发 Bank 冲突，导致共享内存访问被迫**串行化（Serialize）**。
- 在本例中，我们的寄存器布局 `BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])` 将每个 Warp 内的 32 个线程直接映射到列方向上连续的 32 个 32-bit 元素，因此**即使不做 Swizzle，共享内存加载也不会产生 Bank 冲突**。
- 但在其他场景下——例如处理 **16-bit（FP16/BF16）** 或 **8-bit（FP8/INT8）** 元素（或需要转置访问）时，**Swizzling** 与**向量化长度（Vector Length, `vec`）**对于消除 Bank 冲突将变得至关重要。

---

## 多级软件流水线与多缓冲实现（`elementwise_add_pipelined_kernel`）

**软件流水线（Software Pipelining）**是一种用于隐藏彼此异步执行的操作之间延迟的循环优化技术。如果在执行当前分块的加法运算之前，预先发射（Prefetch）下一分块操作数的异步加载，我们就能让下一批数据的访存事务与当前的加法计算及结果写回重叠执行。这需要对共享内存进行**多缓冲（Multi-Buffering）**分配，使共享内存能够同时服务于后台写入的异步拷贝与前台读取的加法计算。

依据不同操作之间的相对延迟，我们可以确定合适的**流水线深度（Pipeline Depth）**——即同时处于在途（In-Flight）状态的预取加载数量。例如，如果一次全局内存加载耗时是加法计算的 3 倍，我们就应当采用深度为 3 的流水线，使每次加载在计算真正需要该操作数之前拥有足够的时间完成。

下面给出完整的辅助设备函数 `issue_loads`、`perform_add`、多级流水线内核 `elementwise_add_pipelined_kernel`、封装启动函数、单元测试及性能基准代码：

```python
@gluon.jit
def issue_loads(copy_idx, a_smem, b_smem, a_ptrs, ystride_a, b_ptrs, xmask, ynumel, y_idx, ystride_b,
                YBLOCK: gl.constexpr, num_buffers: gl.constexpr):
    # Masking the loads by yoffs < ynumel will handle the case where there
    # are fewer blocks to copy than `num_buffers-1`.
    yoffs = copy_idx * YBLOCK + y_idx
    mask = xmask & (yoffs < ynumel)[None, :]
    cp.async_load(a_smem.index(copy_idx % num_buffers),  #
                  a_ptrs + ystride_a * yoffs[None, :], mask)
    cp.async_load(b_smem.index(copy_idx % num_buffers),  #
                  b_ptrs + ystride_b * yoffs[None, :], mask)
    cp.commit_group()
    return copy_idx + 1


@gluon.jit
def perform_add(read_idx, a_smem, b_smem, c_ptrs, ynumel, ystride_c, y_idx, xmask, YBLOCK: gl.constexpr,
                num_buffers: gl.constexpr, layout: gl.constexpr):
    a_val = a_smem.index(read_idx % num_buffers).load(layout)
    b_val = b_smem.index(read_idx % num_buffers).load(layout)
    c_val = a_val + b_val
    yoffs = read_idx * YBLOCK + y_idx
    mask = xmask & (yoffs < ynumel)[None, :]
    gl.store(c_ptrs + ystride_c * yoffs[None, :], c_val, mask=mask)
    return read_idx + 1


@gluon.jit
def elementwise_add_pipelined_kernel(  #
        a_ptr, b_ptr, c_ptr, xnumel, ynumel,  #
        xstride_a, ystride_a, xstride_b, ystride_b, xstride_c, ystride_c,  #
        XBLOCK: gl.constexpr, YBLOCK: gl.constexpr,  #
        smem_layout: gl.constexpr, num_buffers: gl.constexpr,  #
):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    xoffs = pid * XBLOCK + gl.arange(0, XBLOCK, gl.SliceLayout(1, layout))
    a_ptrs = a_ptr + xstride_a * xoffs[:, None]
    b_ptrs = b_ptr + xstride_b * xoffs[:, None]
    c_ptrs = c_ptr + xstride_c * xoffs[:, None]

    y_idx = gl.arange(0, YBLOCK, gl.SliceLayout(0, layout))
    xmask = (xoffs < xnumel)[:, None]

    # New: declare multi-buffered shared memory by adding a pipelining dimension
    # to the descriptors.
    dtype: gl.constexpr = a_ptr.dtype.element_ty
    a_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], layout=smem_layout)
    b_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], layout=smem_layout)
    copy_idx = 0
    read_idx = 0

    # Peel the `num_buffers-1` iterations from the inner loop to prefetch the
    # first set of copies, filling our pipeline.
    for _ in gl.static_range(num_buffers - 1):
        copy_idx = issue_loads(copy_idx, a_smem, b_smem, a_ptrs, ystride_a, b_ptrs, xmask, ynumel, y_idx, ystride_b,
                               YBLOCK, num_buffers)

    # Inner loop iterations with overlapped copies and compute. This is the
    # steady state of the pipeline.
    for _ in range(gl.cdiv(ynumel, YBLOCK) - (num_buffers - 1)):
        # Issue the overlapped copy.
        copy_idx = issue_loads(copy_idx, a_smem, b_smem, a_ptrs, ystride_a, b_ptrs, xmask, ynumel, y_idx, ystride_b,
                               YBLOCK, num_buffers)

        # Wait for `num_buffers-1` copies to complete, which is the last issued
        # copy. We can process that buffer.
        cp.wait_group(num_buffers - 1)
        read_idx = perform_add(read_idx, a_smem, b_smem, c_ptrs, ynumel, ystride_c, y_idx, xmask, YBLOCK, num_buffers,
                               layout)

    # Peeled iterations to drain the pipeline.
    for i in gl.static_range(num_buffers - 1):
        cp.wait_group(num_buffers - 2 - i)
        read_idx = perform_add(read_idx, a_smem, b_smem, c_ptrs, ynumel, ystride_c, y_idx, xmask, YBLOCK, num_buffers,
                               layout)


def elementwise_add_pipelined(A, B, C, XBLOCK=32, YBLOCK=64, num_buffers=2):
    assert A.shape == B.shape == C.shape
    xnumel, ynumel = A.shape
    grid = (triton.cdiv(xnumel, XBLOCK), )
    smem_layout = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    return elementwise_add_pipelined_kernel[grid](
        A, B, C, xnumel, ynumel,  #
        *A.stride(), *B.stride(), *C.stride(),  #
        XBLOCK, YBLOCK, smem_layout, num_buffers)


@pytest.mark.parametrize("xnumel, ynumel", [(1000, 2000), (4000, 120)])
@pytest.mark.parametrize("XBLOCK, YBLOCK", [(32, 64)])
@pytest.mark.parametrize("num_buffers", [1, 2, 3])
@pytest.mark.skipif(not is_ampere_or_newer(), reason="Requires Ampere or newer")
def test_elementwise_add_pipelined(xnumel, ynumel, XBLOCK, YBLOCK, num_buffers):
    a = torch.randn(xnumel, ynumel, device="cuda")
    b = torch.randn(xnumel, ynumel, device="cuda")
    c = torch.empty_like(a, device="cuda")
    elementwise_add_pipelined(a, b, c, XBLOCK, YBLOCK, num_buffers)
    torch.testing.assert_close(a + b, c, atol=0, rtol=0)


if __name__ == "__main__":
    ms = triton.testing.do_bench(lambda: elementwise_add_pipelined(A, B, C, num_buffers=2))
    print(f"elementwise_add_pipelined (double buffer): {get_throughput(ms, C):.2f} TB/s")
    ms = triton.testing.do_bench(lambda: elementwise_add_pipelined(A, B, C, num_buffers=3))
    print(f"elementwise_add_pipelined (triple buffer): {get_throughput(ms, C):.2f} TB/s")
```

### 流水线三阶段与源码注释精译

| 流水线阶段 / 代码片段 | 原文注释中文精译与精确语义说明 |
| :--- | :--- |
| `issue_loads`: `mask = xmask & (yoffs < ynumel)[None, :]` | 使用 `yoffs < ynumel` 对加载施加掩码，可以自然处理总分块数少于 `num_buffers - 1` 的边界情形（越界预取会被安全屏蔽）。 |
| `a_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], ...)` | **新增特性**：在共享内存描述符的形状前增加一个流水线缓冲维度 `num_buffers`，声明环形多缓冲共享内存；后续通过 `.index(idx % num_buffers)` 索引单个槽位。 |
| Prologue：`for _ in gl.static_range(num_buffers - 1):` | 从内层循环剥离（Peel）前 `num_buffers - 1` 次迭代，预先发射第一批异步拷贝，将流水线填满。 |
| Steady State：`for _ in range(gl.cdiv(ynumel, YBLOCK) - (num_buffers - 1)):` | 内层主循环进入拷贝与计算重叠执行的**稳态（Steady State）**：每轮先发射新一次重叠拷贝（此时共 `num_buffers` 组在途）。 |
| `cp.wait_group(num_buffers - 1)` | 原文注释为“等待 `num_buffers - 1` 组以处理对应缓冲”。**精确 PTX 硬件语义注**：`cp.async.wait_group N` 阻塞直至最多仅剩 `N` 个**最新**提交组未完成；由于此前共有 `num_buffers` 组在途，执行 `wait_group(num_buffers - 1)` 恰好保证**最早提交的那 1 组**（即 `read_idx` 所指缓冲）已完成，从而可安全送入 `perform_add`。 |
| Epilogue：`for i in gl.static_range(num_buffers - 1):` | 剥离尾部的 `num_buffers - 1` 次迭代以**排空（Drain）**流水线：依次执行 `cp.wait_group(num_buffers - 2 - i)`（从 `num_buffers - 2` 递减至 `0`）并完成剩余缓冲的计算与写回。 |

---

## 基准性能分析、寄存器压力与本节核心要点

多级软件流水线版本的基准输出如下：

```text
elementwise_add_pipelined (double buffer): 4.20 TB/s
elementwise_add_pipelined (triple buffer): 4.20 TB/s
```

可以看到，使用异步拷贝进行软件流水线化带来了进一步的性能提升（$3.97\text{ TB/s} \to 4.20\text{ TB/s}$）。但值得注意的是，继续增加缓冲区数量（从双缓冲 `num_buffers=2` 增至三缓冲 `num_buffers=3`）并未带来额外加速——这进一步印证了该内核本质上是**访存受限（Memory-Bound）**的。

### 性能瓶颈剖析：寄存器压力（Register Pressure）

阻碍该内核进一步提升性能的一个主要障碍是**寄存器压力（Register Pressure）**。对于每个元素，线程不仅需要保存 32-bit 的计算结果，还需要计算 64-bit 的全局内存地址以及对应的边界掩码。面对两个输入张量（A 与 B）以及输出张量（C），这会消耗大量寄存器，而单个线程的硬件寄存器上限仅为 **256 个**。这也是我们在本内核中不得不采用较小分块尺寸 `[32, 64]` 的根本原因。

在下一篇教程（Gluon 04：TMA 与张量描述符）中，我们将引入**张量描述符（Tensor Descriptors）**与 **TMA（Tensor Memory Accelerator）**，观察硬件地址生成引擎如何以牺牲部分任意寻址灵活性为代价，大幅降低线程级的寄存器压力。

### 本节核心要点（Main Takeaways）

- **异步指令实现访存与计算重叠**：异步硬件指令允许将高延迟的内存操作与算术计算并发重叠执行。
- **提交组跟踪机制**：异步拷贝（`cp.async`）支持全局内存到共享内存的异步读取，并通过**提交组（Commit Groups）**进行完成状态跟踪与同步等待。
- **软件流水线循环优化**：软件流水线（Software Pipelining）是一种通过多缓冲（Multi-Buffering）与循环剥离（Prologue / Steady State / Epilogue）来重叠异步操作的经典循环优化技术。
- **共享内存布局与 Bank 冲突**：与寄存器张量布局一样，共享内存布局直接决定运行性能；选择能够最小化 Bank 冲突的共享内存布局至关重要，而最优共享内存布局同时也是寄存器布局的函数。
