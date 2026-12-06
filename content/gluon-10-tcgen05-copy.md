本教程全面讲解 NVIDIA Blackwell 架构（`sm_100`）中的 **`tcgen05_copy`** 指令——包括它的异步执行模型、与 `tcgen05_mma` 的隐式流水线语义、内存代理（Proxy）同步规则、合法的共享内存与张量内存布局约束，以及在矩阵乘累加（$D = A B + C$）和块缩放矩阵乘法（Block-Scaled MMA）中的实际工程应用。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/10-tcgen05-copy.py`，完整保留全部 436 行可运行 Python/Gluon 代码，并对所有文档字符串、正文说明与内联注释进行逐段中文精译与结构化整理。

---

## `tcgen05_copy` 指令概述与异步执行模型

本教程将介绍 `tcgen05_copy` 指令：如何使用它，以及它的核心应用场景。

`tcgen05_copy` 是一条**异步 Tensor Core 操作指令**，用于将数据从**共享内存（Shared Memory, SMEM）**直接拷贝到**张量内存（Tensor Memory, TMEM）**。与 `tcgen05_mma` 完全一致，`tcgen05_copy` 的完成状态通过绑定在 `mbarrier` 上的 `tcgen05_commit` 进行追踪。单条 `tcgen05_commit` 既可以追踪单次 `tcgen05_copy` 的完成，也可以一次性追踪多次 `tcgen05_copy` 操作的完成：

```python
tcgen05_copy(lhs_smem, lhs_tmem)
tcgen05_copy(acc_smem, acc_tmem)
tcgen05_commit(bar)
mbarrier.wait(bar, phase=phase)
acc = acc_tmem.load()
lhs = lhs_tmem.load()
```

### 与 `tcgen05_mma` 的隐式流水线（Implicit Pipelining）

`tcgen05_copy` 可用于将即将送入 `tcgen05_mma` 指令的数据拷贝至张量内存。由于 `tcgen05_copy` 与 `tcgen05_mma` 之间存在**隐式流水线**关系，尽管 `tcgen05_copy` 是异步执行的，硬件依然保证后续的 MMA 一定在拷贝完成后才开始执行：

```python
tcgen05_copy(smem, lhs_tmem)
tcgen05_mma(lhs_tmem, rhs_smem, acc_tmem)
tcgen05_commit(bar)
mbarrier.wait(bar, phase=phase)
```

这种隐式流水线的硬件根源在于：PTX 层级的 `tcgen05.copy` 与 `tcgen05.mma` 指令均由 SM 上的 **Tensor Core 流水线（Tensor Core Pipe）** 执行。你可以将它理解为一根独立于 SM 其余执行单元异步运行的“单线程张量指令队列”。换言之，所有 `tcgen05_*` 指令都会向该张量流水线按序入队（enqueue）一个 Tensor Core 操作，并严格按顺序（in order）执行。

因此，下面这种连续复用同一块 `lhs_tmem` 缓冲区的写法同样是完全合法的：

```python
tcgen05_copy(lhs_smem0, lhs_tmem)
tcgen05_mma(lhs_tmem, rhs_smem, acc_tmem)
tcgen05_commit(bar)

tcgen05_copy(lhs_smem1, lhs_tmem)
tcgen05_mma(lhs_tmem, rhs_smem, acc_tmem)
```

这是因为第二条 `tcgen05_copy` 只会在前一条 `tcgen05_mma` 执行完毕后才开始执行。也就是说，`tcgen05_copy`、`tcgen05_mma` 和 `tcgen05_commit` 三者全部隐式流水化，并严格按发射顺序执行。

### 异步代理（Async Proxy）与内存栅栏规则

与 `tcgen05_mma` 一样，`tcgen05_copy` 通过**异步代理（Async Proxy）**访问共享内存。因此，在通用代理（Generic Proxy）写入与异步代理读取之间，务必按需插入内存栅栏（Fence）：

```python
lhs_smem.store(value1)
fence_async_shared()
tcgen05_copy(lhs_smem, lhs_tmem)
tcgen05_commit(bar)

mbarrier.wait(bar, phase=phase)
lhs_smem.store(value0)
```

需要注意：**在 `tcgen05_copy` 与第二次写入 `lhs_smem`（`lhs_smem.store(value0)`）之间不需要额外插入 fence**，因为通过 `mbarrier.wait` 等待 `tcgen05_copy` 操作完成这一同步动作，已经隐式地在通用代理与异步代理之间建立了内存栅栏。

使用 `tcgen05_copy` 最棘手的部分在于**正确选择共享内存布局与张量内存布局**：`tcgen05_copy` 仅支持有限的一组指令形状（Instruction Shapes）来执行从共享内存到张量内存的拷贝。

---

## 依赖导入与 Blackwell 设备检测

首先导入 Gluon 语言模块及 Blackwell 专属原语（`TensorMemoryLayout`、`tensor_memory_descriptor`、`allocate_tensor_memory`、`fence_async_shared`、`tcgen05_copy`、`tcgen05_commit`、`tcgen05_mma`、`mbarrier`、`tma`），同时复用前序教程 `07-persistence`（持久瓦片调度器）与 `08-warp-specialization`（环形缓冲区计数器 `Counter`）中的工具组件：

```python
import itertools
import importlib
import pytest
import triton
import torch
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    tensor_memory_descriptor,
    allocate_tensor_memory,
    fence_async_shared,
    tcgen05_copy,
    tcgen05_commit,
    tcgen05_mma,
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

## 基础示例：`tcgen05_copy` 最小验证内核

下面编写一个使用 `tcgen05_copy` 的最小示例内核，用于直观展示从全局内存 → 共享内存 → 张量内存 → 寄存器 → 全局内存的完整闭环，并借此验证共享内存布局与张量内存布局的合法性约束：

```python
@gluon.jit
def tcgen05_copy_kernel(in_ptr, in_stride0, in_stride1, out_ptr, out_stride0, out_stride1, M: gl.constexpr,
                        N: gl.constexpr, smem_layout: gl.constexpr, tmem_layout: gl.constexpr):
    coalesced_2d_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, gl.num_warps()], [1, 0])
    offs_m = gl.arange(0, M, gl.SliceLayout(1, coalesced_2d_layout))
    offs_n = gl.arange(0, N, gl.SliceLayout(0, coalesced_2d_layout))

    input = gl.load(in_ptr + offs_m[:, None] * in_stride0 + offs_n[None, :] * in_stride1)

    # Allocate shared memory and tensor memory with the tile shape [M, N].
    smem = gl.allocate_shared_memory(input.dtype, (M, N), smem_layout)
    tmem = allocate_tensor_memory(input.dtype, (M, N), tmem_layout)

    bar = gl.allocate_shared_memory(gl.int64, [1], gl.constexpr(mbarrier.MBarrierLayout()))
    mbarrier.init(bar, count=1)

    # Copy data from shared memory to tensor memory.
    smem.store(input)
    # Fence generic and async proxies
    fence_async_shared()
    # Issue the async copy
    tcgen05_copy(smem, tmem)
    # Track completion of the async copy
    tcgen05_commit(bar)
    # Wait for the async copy to complete
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)

    # Read the data from tensor memory.
    output = tmem.load()

    # Write using a coalesced layout.
    output = gl.convert_layout(output, coalesced_2d_layout)
    gl.store(out_ptr + offs_m[:, None] * out_stride0 + offs_n[None, :] * out_stride1, output)


def tcgen05_copy_example(M, N, smem_layout, tmem_layout, dtype):
    input = torch.randn(M, N, dtype=dtype, device="cuda")
    output = torch.empty_like(input)
    tcgen05_copy_kernel[(1, )](input, *input.stride(), output, *output.stride(), M, N, smem_layout, tmem_layout)
    # Just check that the input and output are equal.
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

该内核的核心执行流程如下：

1. **合并访存加载（Coalesced 2D Load）**：使用 `BlockedLayout([1, 1], [1, 32], [1, gl.num_warps()], [1, 0])` 沿列维度（最内维）实现合并读取，将 `[M, N]` 瓦片从全局显存加载到寄存器张量 `input`。
2. **分配片上存储与同步屏障**：分别按 `smem_layout` 和 `tmem_layout` 分配 `[M, N]` 大小的 SMEM 与 TMEM 缓冲区，并初始化计数为 `1` 的 `mbarrier`。
3. **通用写入 → 跨代理栅栏 → 异步拷贝 → 提交与等待**：
   - `smem.store(input)` 通过通用代理将数据写入 SMEM；
   - `fence_async_shared()` 确保通用代理的写入对异步代理可见；
   - `tcgen05_copy(smem, tmem)` 将拷贝操作入队至 Tensor Pipe；
   - `tcgen05_commit(bar)` 与 `mbarrier.wait(bar, phase=0)` 同步等待异步拷贝落入 TMEM，随后通过 `mbarrier.invalidate(bar)` 回收屏障。
4. **TMEM 读出与布局转换写回**：调用 `tmem.load()` 将数据从 TMEM 读入寄存器，再经 `gl.convert_layout(output, coalesced_2d_layout)` 转换为合并访存布局后写回全局显存，最后与输入进行零误差比对（`atol=0, rtol=0`）。

---

## 面向 `TensorMemoryLayout` 的合法共享内存布局约束

下面我们探索当 `tcgen05_copy` 的目标张量内存布局为 `TensorMemoryLayout` 时，源共享内存所允许的合法布局组合。在使用 TMA 与 Tensor Core 指令时，`TensorMemoryLayout` 是最常用的目标布局。

回顾一下：`TensorMemoryLayout` **仅支持二维（2D）内存描述符**。当目标布局为 `TensorMemoryLayout` 时，源共享内存布局通常采用 `NVMMASharedLayout`。虽然某些更特殊的布局（例如部分 `SharedLinearLayout`）也被支持，但本教程不展开讨论。

此外，当前针对 `NVMMASharedLayout` 存在以下四项关键限制：

1. **必须启用 Swizzle**：`swizzle_byte_width > 0`。
2. **元素位宽必须为 32 位**：数据类型必须是 32-bit（例如 `gl.float32`）。
3. **行分块尺寸固定**：`TensorMemoryLayout` 的 `blockM` 必须为 `128`。
4. **不可转置**：共享内存布局不能是转置布局（non-transposed）。

下面的参数化单元测试系统性地扫描了在 Blackwell 228 KiB 共享内存上限内所有合法的 `(M, N, TMEM_BLOCK_N, swizzle)` 组合：

```python
configs = []
TMEM_BLOCK_M = 128
for TMEM_BLOCK_N in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    for M, N in itertools.product([128, 256], [16, 32, 64, 128, 256]):
        if M < TMEM_BLOCK_M or N < TMEM_BLOCK_N or M * N * 4 > 228 * 1024:
            continue
        configs.append((M, N, TMEM_BLOCK_N))


@pytest.mark.parametrize("M, N, TMEM_BLOCK_N", configs)
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("swizzle", [32, 64, 128])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_tcgen05_copy_nvmma_shared(M, N, TMEM_BLOCK_N, dtype, swizzle):
    bitwidth = dtype.itemsize * 8
    # There are still some shared memory layouts for which an implementation does not exist.
    if M == 256 and swizzle // TMEM_BLOCK_N >= 8:
        pytest.skip("no tcgen05.copy atom exists for codegen")
    # NVMMASharedLayout swizzle block shape has a minimum size.
    if N < swizzle // dtype.itemsize:
        pytest.skip("block shape along contiguous dimension is too small for the swizzle byte width")

    bitwidth = dtype.itemsize * 8
    smem_layout = gl.NVMMASharedLayout(swizzle_byte_width=swizzle, element_bitwidth=bitwidth, rank=2)
    tmem_layout = TensorMemoryLayout(block=(TMEM_BLOCK_M, TMEM_BLOCK_N), col_stride=32 // bitwidth)
    tcgen05_copy_example(M, N, smem_layout, tmem_layout, dtype)
```

测试中通过两条显式条件过滤掉了当前编译器代码生成或硬件 Swizzle 最小粒度不支持的边界情况：

- `if M == 256 and swizzle // TMEM_BLOCK_N >= 8`：对于部分折叠两段 128 行且单个 Swizzle 周期跨越过多细粒度 `TMEM_BLOCK_N` 的共享内存布局，目前不存在对应的 `tcgen05.copy` 代码生成原语（atom）。
- `if N < swizzle // dtype.itemsize`：`NVMMASharedLayout` 在连续维度（列维度 $N$）上的分块字节宽度不能小于 `swizzle_byte_width`（对 4 字节 `float32` 而言，32B/64B/128B Swizzle 分别要求 $N \ge 8 / 16 / 32$）。

---

## 工程实战：Warp 专职化矩阵乘累加内核（$D = A B + C$）

尽管向 `TensorMemoryLayout` 执行 `tcgen05_copy` 仅支持 32 位数据类型，但这恰好非常适合编写**矩阵乘累加（Matmul Accumulate）**内核：

$$D = A \cdot B + C$$

具体策略是：利用 **TMA** 将 32 位浮点矩阵 $C$ 的瓦片异步加载到共享内存，随后通过 **`tcgen05_copy`** 将其异步拷贝至张量内存累加器缓冲区 `acc_buf`，最后发射带 `use_acc=True` 的 **`tcgen05_mma`**，直接在张量内存中就地累加矩阵乘结果。

在尾声（Epilogue）写回阶段，我们选择使用 `gl.store` 而非 TMA Store 来写出结果瓦片 $D$，原因有二：

1. **节省共享内存**：由于输入矩阵 $C$ 本身就需要占用一块较大的 `float32` 共享内存缓冲区，省去 Epilogue 专用的 SMEM 输出缓冲区可显著降低片上内存压力。
2. **降低 TMA 流水线争用并隐藏写回延迟**：借助 **Warp 专职化（Warp Specialization）** 将 Epilogue 写回与前序 Load/MMA 计算充分重叠，同时避免 Epilogue 争抢 TMA 引擎的硬件流水线带宽。

### 1. 分区共享参数结构体（`PartitionArgs`）

使用 `@gluon.aggregate` 打包跨三个 Warp 专职化分区（Load、MMA、Epilogue）共享的全部 TMA 描述符、全局输出指针、SMEM/TMEM 缓冲区描述符、`mbarrier` 数组以及持久调度器类型：

```python
@gluon.aggregate
class PartitionArgs:
    a_desc: tma.tensor_descriptor
    b_desc: tma.tensor_descriptor
    c_desc: tma.tensor_descriptor
    d_ptr: gl.tensor
    d_stride_m: gl.tensor
    d_stride_n: gl.tensor
    a_bufs: gl.shared_memory_descriptor
    b_bufs: gl.shared_memory_descriptor
    load_empty_bars: gl.shared_memory_descriptor
    load_ready_bars: gl.shared_memory_descriptor
    c_buf: gl.shared_memory_descriptor
    c_empty_bar: gl.shared_memory_descriptor
    c_ready_bar: gl.shared_memory_descriptor
    acc_bufs: tensor_memory_descriptor
    acc_empty_bars: gl.shared_memory_descriptor
    acc_ready_bars: gl.shared_memory_descriptor
    SchedulerImpl: gl.constexpr
```

### 2. 加载分区（`matmul_accumulate_load_partition`）

加载分区负责遍历当前 SM 分到的每一个输出瓦片 `(pid_m, pid_n)`：首先等待 `c_empty_bar` 就绪并发起 $C$ 瓦片的 TMA 异步加载，随后沿 $K$ 维度循环，通过多缓冲槽位（`num_buffers`）流水线式发起 $A$、$B$ 瓦片的 TMA 异步加载：

```python
@gluon.jit
def matmul_accumulate_load_partition(p):
    BLOCK_M: gl.constexpr = p.c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = p.c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = p.a_desc.block_type.shape[1]
    K = p.a_desc.shape[1]

    c_phase = 1
    state = t8.Counter.create(1, p.load_empty_bars.shape[0])
    scheduler = p.SchedulerImpl.initialize(p.c_desc.shape[0], p.c_desc.shape[1], BLOCK_M, BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        # Issue the async TMA load for the C tile.
        mbarrier.wait(p.c_empty_bar, c_phase)
        mbarrier.expect(p.c_ready_bar, p.c_desc.block_type.nbytes)
        tma.async_load(p.c_desc, [off_m, off_n], p.c_ready_bar, p.c_buf)
        c_phase ^= 1
        # Inner loop loads.
        for k in range(0, K, BLOCK_K):
            bar = p.load_ready_bars.index(state.index)
            mbarrier.wait(p.load_empty_bars.index(state.index), state.phase)
            mbarrier.expect(bar, p.a_desc.block_type.nbytes + p.b_desc.block_type.nbytes)
            tma.async_load(p.a_desc, [off_m, k], bar, p.a_bufs.index(state.index))
            tma.async_load(p.b_desc, [k, off_n], bar, p.b_bufs.index(state.index))
            state = state.next()
```

### 3. MMA 分区（`matmul_accmulate_mma_partition`）

MMA 分区体现了 `tcgen05_copy` 隐式流水线的精髓：

- 因为从全局显存加载 $C$ 通常比上一个 Epilogue 释放累加器耗时更长，所以先等待 `c_ready_bar`，再等待 `acc_empty_bars`；
- 发射 `tcgen05_copy(p.c_buf, acc_buf)` 后，立即调用 `tcgen05_commit(p.c_empty_bar)`，以便拷贝完成后尽快释放 `c_buf` 供加载分区预取下一个瓦片的 $C$；
- **无需在 `tcgen05_copy` 之后等待拷贝完成**，直接进入 $K$ 维主循环发射 `tcgen05_mma(..., use_acc=True)`，Tensor Pipe 的按序执行保证第一次 MMA 必然在 `tcgen05_copy` 完成后启动；
- 主循环结束后调用 `tcgen05_commit(p.acc_ready_bars.index(acc_state.index))`，通知 Epilogue 分区消费累加结果。

```python
@gluon.jit
def matmul_accmulate_mma_partition(p):
    BLOCK_M: gl.constexpr = p.c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = p.c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = p.a_desc.block_type.shape[1]
    K = p.a_desc.shape[1]

    c_phase = 0
    load_state = t8.Counter.create(0, p.load_empty_bars.shape[0])
    acc_state = t8.Counter.create(1, p.acc_empty_bars.shape[0])
    scheduler = p.SchedulerImpl.initialize(p.c_desc.shape[0], p.c_desc.shape[1], BLOCK_M, BLOCK_N)
    for _ in range(scheduler.get_num_tiles()):
        # We expect the load of C to take longer than the previous epilogue to
        # release the accumulator, so acquire c_buf first.
        mbarrier.wait(p.c_ready_bar, c_phase)
        mbarrier.wait(p.acc_empty_bars.index(acc_state.index), acc_state.phase)
        acc_buf = p.acc_bufs.index(acc_state.index)
        tcgen05_copy(p.c_buf, acc_buf)
        # Release c_buf when the copy is complete. We don't need to wait for the
        # copy to complete because it will be implicitly pipelined with the first MMA.
        tcgen05_commit(p.c_empty_bar)
        c_phase ^= 1
        for k in range(0, K, BLOCK_K):
            # Wait for the operands to be ready.
            mbarrier.wait(p.load_ready_bars.index(load_state.index), load_state.phase)
            # Issue the MMA and release the load buffers then it completes.
            tcgen05_mma(p.a_bufs.index(load_state.index), p.b_bufs.index(load_state.index), acc_buf, use_acc=True)
            tcgen05_commit(p.load_empty_bars.index(load_state.index))
            load_state = load_state.next()
        # Release the accumulator when the last MMA is complete.
        tcgen05_commit(p.acc_ready_bars.index(acc_state.index))
        acc_state = acc_state.next()
```

### 4. 尾声分区（`matmul_accumulate_epilogue_partition`）

尾声分区等待累加器就绪后，通过 `.load()` 将 TMEM 数据读入寄存器并立即通过 `mbarrier.arrive` 释放该 TMEM 累加器槽位（与双缓冲配合，使 MMA 分区可以立即处理下一个瓦片），然后转换布局并合并写回全局显存：

```python
@gluon.jit
def matmul_accumulate_epilogue_partition(p):
    BLOCK_M: gl.constexpr = p.c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = p.c_desc.block_type.shape[1]

    coalesced_2d_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, gl.num_warps()], [1, 0])
    range_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, coalesced_2d_layout))
    range_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, coalesced_2d_layout))

    acc_state = t8.Counter.create(0, p.acc_empty_bars.shape[0])
    scheduler = p.SchedulerImpl.initialize(p.c_desc.shape[0], p.c_desc.shape[1], BLOCK_M, BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        # Wait for the accumulator.
        mbarrier.wait(p.acc_ready_bars.index(acc_state.index), acc_state.phase)
        acc = p.acc_bufs.index(acc_state.index).load()
        mbarrier.arrive(p.acc_empty_bars.index(acc_state.index), count=1)
        acc_state = acc_state.next()
        offs_m = (off_m + range_m)
        offs_n = (off_n + range_n)
        # This `convert_layout` is fairly expensive and it uses a lot of shared
        # memory, because the default TMEM register layout assigns contiguous
        # columns to the same thread, but the coalesced layout assigns
        # contiguous columns to different threads for efficient global writes.
        # We could subtile the store to reduce the shared memory usage.
        acc = gl.convert_layout(acc, coalesced_2d_layout)
        gl.store(p.d_ptr + offs_m[:, None] * p.d_stride_m + offs_n[None, :] * p.d_stride_n, acc)
```

> **源码注释提示**：此处的 `gl.convert_layout` 开销较高且会消耗大量共享内存，因为默认的 TMEM 寄存器布局将同一行的连续列元素分配给同一个线程，而合并全局写回布局为了高效合并访存，需要将连续列分配给不同的线程。工程上可以通过对写出过程进行**子分块（Subtiling）**来显著降低共享内存占用。

### 5. 顶层持久内核、宿主机启动器与正确性测试

顶层内核分配 $A/B$ 多缓冲 SMEM、单缓冲 $C$ SMEM、双缓冲 TMEM 累加器以及全部 `mbarrier`，并通过 `gl.warp_specialize` 启动三个专职分区（其中默认主分区执行 Epilogue，额外分配 2 个各占 1 个 Warp、每个线程限额 24 个寄存器的辅助分区分别执行 MMA 与 Load）：

```python
@gluon.jit(do_not_specialize=["d_stride_m", "d_stride_n"])
def matmul_accumulate_kernel(a_desc, b_desc, c_desc, d_ptr, d_stride_m, d_stride_n, SchedulerImpl: gl.constexpr,
                             num_buffers: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype

    a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
    load_empty_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    load_ready_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(load_empty_bars.index(i), count=1)
        mbarrier.init(load_ready_bars.index(i), count=1)

    c_buf = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)
    c_empty_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    c_ready_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(c_empty_bar, count=1)
    mbarrier.init(c_ready_bar, count=1)

    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_bufs = allocate_tensor_memory(gl.float32, [2, BLOCK_M, BLOCK_N], tmem_layout)
    acc_empty_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    acc_ready_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(acc_empty_bars.index(i), count=1)
        mbarrier.init(acc_ready_bars.index(i), count=1)

    p = PartitionArgs(a_desc, b_desc, c_desc, d_ptr, d_stride_m, d_stride_n, a_bufs, b_bufs, load_empty_bars,
                      load_ready_bars, c_buf, c_empty_bar, c_ready_bar, acc_bufs, acc_empty_bars, acc_ready_bars,
                      SchedulerImpl)
    gl.warp_specialize([
        (matmul_accumulate_epilogue_partition, (p, )),
        (matmul_accmulate_mma_partition, (p, )),
        (matmul_accumulate_load_partition, (p, )),
    ], [1, 1], [24, 24])


def matmul_accumulate(A, B, C, BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_SIZE_M=8, num_buffers=3):
    SchedulerImpl = t7.GroupedPersistentTileScheduler(GROUP_SIZE_M)
    M, N = C.shape

    dtype = getattr(gl, str(A.dtype).split('.')[1])
    acc_dtype = getattr(gl, str(C.dtype).split('.')[1])
    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], dtype)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], dtype)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], acc_dtype)

    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)
    D = torch.empty((M, N), dtype=C.dtype, device="cuda")

    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_pid = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_sms, num_pid), )
    matmul_accumulate_kernel[grid](a_desc, b_desc, c_desc, D, *D.stride(), SchedulerImpl, num_buffers)
    return D


@pytest.mark.parametrize("M, N, K", [(1024, 1024, 2048), (4096, 4096, 4096)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N", [(128, 128), (128, 64)])
@pytest.mark.parametrize("BLOCK_K, num_buffers", [(64, 3)])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_matmul_accumulate(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, dtype):
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=dtype, device="cuda")
    B = torch.randn(K, N, dtype=dtype, device="cuda")
    C = torch.randn(M, N, dtype=torch.float32, device="cuda")
    D = matmul_accumulate(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers=num_buffers)
    torch.testing.assert_close(A @ B + C, D, atol=5e-3, rtol=1e-2)
```

---

## 另一核心应用场景：块缩放 MMA（`tcgen05_mma_scaled`）与总结

`tcgen05_copy` 的另一项极其重要的应用场景是：**将张量缩放因子（Tensor Scales）从共享内存异步拷贝到张量内存，供 `tcgen05_mma_scaled` 指令使用**。下一篇教程将详细展开 `tcgen05_mma_scaled`，目前只需掌握以下核心机制：

- 传递给 `tcgen05_mma_scaled` 的张量缩放因子**必须驻留在张量内存（TMEM）中**；
- 缩放因子在张量内存中的布局必须为 **`TensorMemoryScalesLayout`**；
- 如果我们先通过 TMA 将缩放因子异步加载到共享内存，就可以紧接着使用 `tcgen05_copy` 高效地将其送入张量内存，并与随后的 `tcgen05_mma_scaled` 指令形成隐式硬件流水线：

```python
tma.async_load(a_scale_desc, ..., bar, a_scale_buf)
tma.async_load(b_scale_desc, ..., bar, b_scale_buf)
mbarrier.wait(bar, phase)

tcgen05_copy(a_scale_buf, a_scale_tmem)
tcgen05_copy(b_scale_buf, b_scale_tmem)
tcgen05_mma_scaled(a_buf, b_buf, acc_tmem, a_scale_tmem, b_scale_tmem, ...)
tcgen05_commit(mma_bar)
```

### 本教程核心要点总结

本教程的核心收获在于掌握如何使用 `tcgen05_copy` 实现从共享内存到张量内存的异步拷贝：

1. **布局支持范围**：`tcgen05_copy` 并不支持任意布局，但覆盖了典型的 `NVMMASharedLayout`（以及用于块缩放因子的专用布局）。
2. **绕过寄存器文件，消除压力与延迟**：在特定场景（如累加器预加载、块缩放因子供给）下，它无需让数据经由寄存器文件绕行（round-trip through registers），从而避免剧增寄存器压力与缓慢的搬运开销。
3. **异步且隐式流水化**：作为 Tensor Core 流水线上的原生异步指令，`tcgen05_copy` 可与其他 `tcgen05` 指令（如 `tcgen05_mma`、`tcgen05_mma_scaled`、`tcgen05_commit`）无缝隐式流水线衔接。
