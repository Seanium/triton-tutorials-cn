本教程介绍 **Warp 特化（Warp Specialization）** 技术。在典型的 GPU 内核中，内核内的所有 Warp 都以并行切片的方式执行相同的任务；而在 Warp 特化模式下，内核内不同的 Warp 被分配去执行截然不同的专职任务。通过本节，你将系统掌握 `gl.warp_specialize` 的分区编程模型、生产者-消费者 `mbarrier` 环形缓冲区同步、跨分区异步共享内存栅栏 `fence_async_shared()`、动态寄存器预算分配，以及基于 Hopper/Blackwell 硬件特性构建的 Warp 特化逐元素加法与持久化 `tcgen05` 矩阵乘法（GEMM）内核。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/08-warp-specialization.py`，完整保留全部 644 行可运行 Python/Gluon 代码，并对所有文档字符串、正文说明、内联注释与实测基准数据进行逐段中文精译与结构化整理。

---

## Warp 特化概述与执行权衡

在传统的 GPU 内核中，线程块（CTA）内的所有 Warp 都对同一份计算任务执行并行的分片计算。而 **Warp 特化（Warp Specialization）** 则是一种将不同职责拆解并映射到不同 Warp 集合的编程范式——内核中不同的 Warp 执行完全不同的任务。

借助 Warp 特化，我们可以将内核中相互独立的阶段分配到不同的 Warp 上以实现**重叠执行（Overlap Execution）**：
- **缩短单 Warp 关键路径**：每个 Warp 只需关注自身专职子任务，从而最小化各自的关键路径，并交由硬件 Warp 调度器（Warp Scheduler）动态调度各 Warp。
- **解耦非异步操作与硬件单元**：无需依赖脆弱且精密的 SASS 级指令交织（Instruction Interleaving），即可将作用于不同硬件执行单元的非异步操作自然重叠。

然而，Warp 特化并非零成本，它会引入以下三类系统级代价：
1. **额外的同步开销**：不同职责的 Warp 之间必须通过屏障（Barrier）协调数据生产与消费。
2. **更高的共享内存（SMEM）占用**：用于在不同 Warp 分区之间传递中间数据的缓冲区可能需要额外的共享内存空间。
3. **更高的整体寄存器压力**：由于总 Warp 数增加，如何为各分区合理划分寄存器预算变得至关重要。

> **硬件架构前提**：Gluon 中的 Warp 特化特性仅支持 **NVIDIA Hopper（`sm_90`）及更新架构的 GPU**。

---

## 环境依赖与硬件能力检测

首先导入 Gluon 核心语言模块、Hopper TMA 与 `mbarrier` 原语、Blackwell `tcgen05` 张量内存与 MMA 接口，并复用前置教程（`03-async-copy`、`04-tma`、`07-persistence`）中的吞吐计算与持久化调度器工具。若当前环境存在 CUDA 设备，同时初始化 cuBLASLt 工作空间用于后续矩阵乘法性能基线对比：

```python
import pytest
import torch
import triton
import importlib
from functools import partial
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import tma, mbarrier, fence_async_shared
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    tensor_memory_descriptor,
    allocate_tensor_memory,
    tcgen05_mma,
    tcgen05_commit,
)

if torch.cuda.is_available():
    from triton._C.libtriton import nvidia
    cublas_workspace = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    cublas = nvidia.cublas.CublasLt(cublas_workspace)
else:
    cublas = None

# Re-use utilities from the previous tutorial.
t3 = importlib.import_module("03-async-copy")
t4 = importlib.import_module("04-tma")
t7 = importlib.import_module("07-persistence")


def is_hopper_or_newer():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] >= 9


def is_blackwell():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] == 10


if __name__ == "__main__" and not is_hopper_or_newer():
    raise RuntimeError("This tutorial requires Hopper or newer NVIDIA GPU")
```

---

## 实战一：Warp 特化逐元素加法（Elementwise Add）

### 分区（Partition）划分与寄存器预算原则

我们重新审视逐元素加法（`elementwise_add`）内核，并为其构建一个 Warp 特化版本。在 Warp 特化内核中，负责执行特定任务的 Warp 集合被称为**分区（Partition）**，每个分区可以拥有不同数量的 Warp 与不同的每线程寄存器配额。

第一步是规划内核包含哪些分区以及各自分配多少寄存器。Warp 特化的一大核心优势在于：**仅操作标量（Scalar）值的分区只需要 1 个 Warp 且极少寄存器**。例如：
- **加载分区（`load_partition`）**：仅负责发起异步 TMA 加载（`tma.async_load`），分配 **1 个 Warp、24 个寄存器**（24 是我们可以分配给单个 Warp 的硬件最小寄存器数）。
- **存储分区（`store_partition`）**：仅负责发起异步 TMA 存储（`tma.async_store`），同样分配 **1 个 Warp、24 个寄存器**。
- **计算分区（`compute_partition`）**：分配 **4 个或 8 个 Warp**，专门执行向量加法计算。

精确估算最优的寄存器配额通常十分困难，往往需要结合反复试验（Trial and Error）、性能剖析（Profiling）以及自动调优（Autotuning）。分区之间则必须使用 `mbarrier` 构成的生产者-消费者（Producer-Consumer）成对屏障进行同步通信。

### 默认分区（Default Partition）与工作分区（Worker Partition）的接口规范

编写 Warp 特化内核时，必须为每个分区编写一个独立的 `@gluon.jit` 设备函数，并遵循以下约束：
1. **默认分区（Default Partition）**：必须指定其中一个分区为默认分区。默认分区的 Warp 数始终等于启动内核时传入的 `num_warps`。**只有默认分区可以接收张量（Tensor）类型的参数**，且其函数签名可以与工作分区不同。
2. **工作分区（Worker Partitions）**：其余所有分区均为工作分区，它们可以拥有各自不同的 Warp 数量与寄存器预算（通过 `worker_num_warps` 和 `worker_num_regs` 列表传入），但**所有工作分区函数的参数签名必须完全一致**，且不能接收张量参数。

简明勾勒本例的三个分区数据流：
- **加载分区**将输入块从全局内存异步加载到共享内存（SMEM），并通知计算分区数据就绪；
- **计算分区**消费共享内存中的操作数并完成向量加法，再将结果写入输出共享内存，通知存储分区；
- **存储分区**等待结果就绪后发起异步 TMA 存储写回全局内存，并在流水线释放槽位时通知计算分区复用缓冲区。

### 跨分区的异步共享内存代理同步（`fence_async_shared`）

回顾前置教程：我们需要 `fence_async_shared()` 来同步**异步代理（Async Proxy，如 TMA 引擎）**与**通用代理（Generic Proxy，如常规 Warp 的 `smem.load()` / `smem.store()`）**。**即使两次共享内存访问发生在不同的分区中，且已经通过 `mbarrier.arrive` / `mbarrier.wait` 建立了偏序关系，该栅栏依然不可或缺**：

- **场景 A：通用写 SMEM $\rightarrow$ 异步 TMA 写回全局内存**

```python
smem.store(value)  # in partition A
fence_async_shared()
mbarrier.arrive(bar, count=1)

mbarrier.wait(bar, phase=0)  # in partition B
tma.async_store(desc, [0, 0], smem)
```

必须在共享内存写入（`smem.store`）与 TMA 异步存储（`tma.async_store`）之间的某个位置插入 `fence_async_shared()`。

- **场景 B：通用读 SMEM $\rightarrow$ 异步 TMA 覆写该 SMEM 缓冲区**

```python
value = smem.load()
mbarrier.arrive(bar, count=1)

mbarrier.wait(bar, phase=0)
fence_async_shared()
tma.async_load(desc, [0, 0], bar, smem)
```

必须在共享内存读取（`smem.load`）与下一次覆写同一缓冲区的 TMA 异步加载（`tma.async_load`）之间的某个位置插入 `fence_async_shared()`（在本教程后面的 `compute_partition` 中，该栅栏放在 `smem.load()` 之后、`mbarrier.arrive(load_empty_bar)` 之前）。

---

### 三个分区的完整实现：`load_partition`、`store_partition` 与 `compute_partition`

下面完整给出逐元素加法的三个分区函数实现。注意所有分区在内层循环中都必须拥有完全一致的迭代次数 `gl.cdiv(ynumel, YBLOCK)`，以确保生产者-消费者之间的 `mbarrier` 索引（`index`）与翻转相位（`phase`）严格对齐：

- **`load_partition`（生产者，1 Warp / 24 Regs）**：
  - 使用 `index = i % num_buffers` 与 `phase = i // num_buffers & 1` 遍历环形缓冲区。
  - 由于 `mbarrier` 初始化时默认视为“Phase 1 已完成”，首次等待空槽位时调用 `mbarrier.wait(load_empty_bar, phase ^ 1)`（首轮 `phase = 0`，故等待 `phase ^ 1 = 1` 立即通过），从而允许生产者直接启动流水线预填充。
  - 确认槽位为空后，通过 `mbarrier.expect` 注册预期到达的 TMA 事务字节数（`a_desc.block_type.nbytes + b_desc.block_type.nbytes`），并向 `a_buf` 与 `b_buf` 发起 `tma.async_load`，完成后硬件自动通知 `load_ready_bar`。
- **`store_partition`（消费者，1 Warp / 24 Regs）**：
  - 通过软件流水线保持最多 `outstanding_stores = num_buffers - 1` 个在途（In-Flight）TMA 存储请求。
  - 等待 `c_ready_bar` 在当前 `phase` 就绪后发起 `tma.async_store`。
  - 调用 `tma.store_wait(outstanding_stores, deps=[c_bufs])` 确保最早的一个在途存储已经读完对应 SMEM，再带谓词 `pred=i >= outstanding_stores` 对 `(i - outstanding_stores) % num_buffers` 对应的 `c_empty_bar` 调用 `mbarrier.arrive`，通知计算分区该槽位可安全复用。
  - 循环结束后，由于已等待最后一个 `c` 块完成生产，其余分区此时均已退出，最后调用 `tma.store_wait(0, deps=[c_bufs])` 排空所有未完成的全局写回即可。
- **`compute_partition`（默认分区，4 或 8 Warps）**：
  - 作为默认分区，拥有与工作分区不同的精简函数签名，直接接收 `barriers, buffers, ynumel, YBLOCK, layout`。
  - 等待 `load_ready_bar` 后从 SMEM 读取 `a_val`、`b_val`，随即插入 `fence_async_shared()` 并通知 `load_empty_bar` 释放输入缓冲区。
  - 计算 `c_val = a_val + b_val`，等待 `c_empty_bar`（初始相位取反 `store_phase ^ 1`），将结果写入 `c_buf`，插入 `fence_async_shared()` 后通知 `c_ready_bar`。

```python
@gluon.jit
def load_partition(descs, barriers, buffers, xoff, numel, YBLOCK: gl.constexpr):
    # Unpack the arguments.
    a_desc, b_desc, c_desc = descs
    load_empty_bars, load_ready_bars, c_empty_bars, c_ready_bars = barriers
    a_bufs, b_bufs, c_bufs = buffers
    xnumel, ynumel = numel

    num_buffers: gl.constexpr = a_bufs.type.shape[0]

    # All the partitions need to have the same number of inner loop iterations.
    for i in range(gl.cdiv(ynumel, YBLOCK)):
        index = i % num_buffers
        phase = i // num_buffers & 1
        a_buf = a_bufs.index(index)
        b_buf = b_bufs.index(index)
        load_empty_bar = load_empty_bars.index(index)
        load_ready_bar = load_ready_bars.index(index)

        # Wait for the current buffers to be empty. Recall that mbarriers are
        # initialized to phase 1 complete, so we wait starting with phase 1 to
        # allow the producer to begin filling the pipeline.
        mbarrier.wait(load_empty_bar, phase ^ 1)

        # Okay, a_buf and b_buf are empty. Issue the TMA loads, and have them
        # signal the operand buffers as ready when they complete.
        yoff = i * YBLOCK
        mbarrier.expect(load_ready_bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [xoff, yoff], load_ready_bar, a_buf)
        tma.async_load(b_desc, [xoff, yoff], load_ready_bar, b_buf)


@gluon.jit
def store_partition(descs, barriers, buffers, xoff, numel, YBLOCK: gl.constexpr):
    a_desc, b_desc, c_desc = descs
    load_empty_bars, load_ready_bars, c_empty_bars, c_ready_bars = barriers
    a_bufs, b_bufs, c_bufs = buffers
    xnumel, ynumel = numel

    # This partition consumes the addition result, passed over smem, and stores
    # them to global memory.
    num_buffers: gl.constexpr = c_bufs.type.shape[0]
    # We will keep `num_buffers-1` stores in flight by software pipelining.
    outstanding_stores: gl.constexpr = num_buffers - 1

    for i in range(gl.cdiv(ynumel, YBLOCK)):
        index = i % num_buffers
        phase = i // num_buffers & 1
        c_buf = c_bufs.index(index)
        c_ready_bar = c_ready_bars.index(index)

        # Wait for the compute partition to produce c.
        mbarrier.wait(c_ready_bar, phase)
        yoff = i * YBLOCK
        tma.async_store(c_desc, [xoff, yoff], c_buf)

        tma.store_wait(outstanding_stores, deps=[c_bufs])
        c_empty_bar = c_empty_bars.index((i - outstanding_stores) % num_buffers)
        # Signal the compute partition that the buffer `outstanding_stores`
        # iterations ago is consumed, predicated on there having been at least
        # that many outstanding stores.
        mbarrier.arrive(c_empty_bar, count=1, pred=i >= outstanding_stores)

    # Since we waited for the last value of c, all the other partitions have
    # exited by now. We just need the final stores to complete.
    tma.store_wait(0, deps=[c_bufs])


# The default partition can have a different signature than the worker partition
# functions.
@gluon.jit
def compute_partition(barriers, buffers, ynumel, YBLOCK: gl.constexpr, layout: gl.constexpr):
    load_empty_bars, load_ready_bars, c_empty_bars, c_ready_bars = barriers
    a_bufs, b_bufs, c_bufs = buffers

    num_load_buffers: gl.constexpr = a_bufs.type.shape[0]
    num_store_buffers: gl.constexpr = c_bufs.type.shape[0]

    for i in range(gl.cdiv(ynumel, YBLOCK)):
        load_index = i % num_load_buffers
        load_phase = i // num_load_buffers & 1
        a_buf = a_bufs.index(load_index)
        b_buf = b_bufs.index(load_index)
        load_ready_bar = load_ready_bars.index(load_index)
        load_empty_bar = load_empty_bars.index(load_index)

        # Wait for the operands then consume them.
        mbarrier.wait(load_ready_bar, load_phase)
        a_val = a_buf.load(layout)
        b_val = b_buf.load(layout)
        # Fence before signalling the load partitions so the TMA load is
        # ordered with the shared load.
        fence_async_shared()
        mbarrier.arrive(load_empty_bar, count=1)

        c_val = a_val + b_val

        store_idx = i % num_store_buffers
        store_phase = i // num_store_buffers & 1
        c_buf = c_bufs.index(store_idx)
        c_empty_bar = c_empty_bars.index(store_idx)
        c_ready_bar = c_ready_bars.index(store_idx)

        mbarrier.wait(c_empty_bar, store_phase ^ 1)
        c_buf.store(c_val)
        # Fence to order with TMA store.
        fence_async_shared()
        mbarrier.arrive(c_ready_bar, count=1)
```

---

### 内核装配、`gl.warp_specialize` 与 `maxnreg` 寄存器配额

在顶层内核 `elementwise_add_warp_specialized_kernel` 中，我们先统一分配共享内存缓冲区与 `mbarrier` 数组并逐一初始化（`count=1`），随后调用 `gl.warp_specialize` 声明 Warp 特化区域：

- **参数结构**：
  - 第 1 参数为 `(partition_fn, args_tuple)` 列表：首项为**默认分区**（本例为 `compute_partition`，可接收张量参数），其余项为**工作分区**（本例为 `load_partition` 与 `store_partition`，不可接收张量参数且签名必须一致）。
  - 第 2 参数 `worker_num_warps`（此处为 `[1, 1]`）：分别指定各工作分区所需的 Warp 数量。
  - 第 3 参数 `worker_num_regs`（此处为 `[24, 24]`）：分别指定各工作分区的每线程寄存器预算。
- **NVIDIA GPU 的 Warpgroup 级分配规则**：
  - 在 Hopper/Blackwell 架构上，Warp 与寄存器的动态重新分配是以 **Warpgroup（连续 4 个 Warp）** 为粒度进行的，因此整个内核实际占用的总 Warp 数会向上取整到 4 的倍数。
  - 编译器会自动排布各个分区的 Warp，以尽可能降低实际寄存器消耗；而**默认分区将获得基于内核启动参数 `maxnreg` 扣除工作分区占用后剩余的全部寄存器预算**。
- **显式设置 `maxnreg` 以控制占用率（Occupancy）**：
  - 默认情况下，Warp 特化内核假设 `maxnreg=256`（单线程硬件上限）来计算寄存器重分配方案。
  - 为了避免过度占用 SM 寄存器文件导致占用率受限，宿主机启动器应主动设定 `maxnreg`（本例为 `maxnreg=128`）。由于总 Warp 数为 `num_warps + 4`（工作分区 `[1, 1]` 共 2 个 Warp 向上取整为 1 个 Warpgroup 即 4 个 Warp），整个 CTA 的寄存器总开销为：
    $$\text{Total Regs per CTA} = \text{maxnreg} \times (\text{num\_warps} + 4) \times 32$$
  - 在规划目标占用率时，必须将该公式纳入 SM 65,536 寄存器总容量的核算中。

```python
@gluon.jit
def elementwise_add_warp_specialized_kernel(  #
        a_desc, b_desc, c_desc,  #
        xnumel, ynumel, XBLOCK: gl.constexpr, YBLOCK: gl.constexpr,  #
        num_load_buffers: gl.constexpr, num_store_buffers: gl.constexpr, num_warps: gl.constexpr):
    # Pick a layout that makes it easy to avoid bank conflicts.
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, num_warps], [1, 0])

    # Allocate all the buffers and barriers.
    a_bufs = gl.allocate_shared_memory(a_desc.dtype, [num_load_buffers] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(b_desc.dtype, [num_load_buffers] + b_desc.block_type.shape, b_desc.layout)
    c_bufs = gl.allocate_shared_memory(c_desc.dtype, [num_store_buffers] + c_desc.block_type.shape, c_desc.layout)
    load_empty_bars = gl.allocate_shared_memory(gl.int64, [num_load_buffers, 1], mbarrier.MBarrierLayout())
    load_ready_bars = gl.allocate_shared_memory(gl.int64, [num_load_buffers, 1], mbarrier.MBarrierLayout())
    c_empty_bars = gl.allocate_shared_memory(gl.int64, [num_store_buffers, 1], mbarrier.MBarrierLayout())
    c_ready_bars = gl.allocate_shared_memory(gl.int64, [num_store_buffers, 1], mbarrier.MBarrierLayout())

    for i in gl.static_range(num_load_buffers):
        mbarrier.init(load_empty_bars.index(i), count=1)
        mbarrier.init(load_ready_bars.index(i), count=1)
    for i in gl.static_range(num_store_buffers):
        mbarrier.init(c_empty_bars.index(i), count=1)
        mbarrier.init(c_ready_bars.index(i), count=1)

    descs = (a_desc, b_desc, c_desc)
    barriers = (load_empty_bars, load_ready_bars, c_empty_bars, c_ready_bars)
    buffers = (a_bufs, b_bufs, c_bufs)
    numel = (xnumel, ynumel)

    pid = gl.program_id(0)
    xoff = pid * XBLOCK

    # `gl.warp_specialize` declares a warp-specialized section of the kernel.
    # It accepts arguments for the default partition function, which can include
    # tensors, and the default partition function. It takes arguments for all
    # the worker partitions, which cannot include tensors, and takes a list of
    # worker partition functions. The warps and register budget for each
    # partition are passed as lists.
    #
    # Note that warp and register allocation on NVIDIA GPUs is by warpgroup,
    # which are 4 consecutive warps. The number of warps used by a kernel is
    # rounded to the nearest multiple of 4. The compiler tries to organize the
    # warps to reduce the amount of registers allocated. The default partition
    # receives whatever registers are left over, based on `maxnreg` passed to
    # the kernel.
    gl.warp_specialize([
        (compute_partition, (barriers, buffers, ynumel, YBLOCK, layout)),
        (load_partition, (descs, barriers, buffers, xoff, numel, YBLOCK)),
        (store_partition, (descs, barriers, buffers, xoff, numel, YBLOCK)),
    ], [1, 1], [24, 24])


def elementwise_add_warp_specialized(a, b, c, XBLOCK=32, YBLOCK=64,  #
                                     num_load_buffers=2, num_store_buffers=2, num_warps=4):
    xnumel, ynumel = a.shape
    grid = (triton.cdiv(xnumel, XBLOCK), )

    block_shape = [XBLOCK, YBLOCK]
    layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape, layout)
    b_desc = TensorDescriptor.from_tensor(b, block_shape, layout)
    c_desc = TensorDescriptor.from_tensor(c, block_shape, layout)

    # By default, a warp-specialized kernel assumes maxnreg=256, the maximum
    # allowed per thread, in order to determine how to reallocate registers.
    # We need to intentionally set the register limit. Since the kernel will
    # have `num_warps+4` warps total, register usage will be
    #
    #     maxnreg * (num_warps+4) * 32
    #
    # Keep this in mind when deciding how much occupancy you want.
    elementwise_add_warp_specialized_kernel[grid](  #
        a_desc, b_desc, c_desc, xnumel, ynumel,  #
        XBLOCK, YBLOCK, num_load_buffers, num_store_buffers,  #
        num_warps=num_warps, maxnreg=128)
```

---

### 单元测试与 GB200 性能基准结果

下面对 `elementwise_add_warp_specialized` 进行参数化正确性测试，并在 $32768 \times 32768$ FP32 张量上与教程 `04-tma.py` 的软件流水线 TMA 版本进行吞吐量对比：

```python
@pytest.mark.parametrize("xnumel, ynumel", [(1000, 2000), (4000, 120)])
@pytest.mark.parametrize("XBLOCK, YBLOCK", [(32, 64)])
@pytest.mark.parametrize("num_load_buffers, num_store_buffers", [(1, 1), (2, 2)])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_elementwise_add_warp_specialized(xnumel, ynumel, XBLOCK, YBLOCK, num_load_buffers, num_store_buffers,
                                          num_warps):
    a = torch.randn(xnumel, ynumel, device="cuda")
    b = torch.randn(xnumel, ynumel, device="cuda")
    c = torch.empty_like(a, device="cuda")
    elementwise_add_warp_specialized(a, b, c, XBLOCK, YBLOCK, num_load_buffers, num_store_buffers, num_warps)
    torch.testing.assert_close(a + b, c, atol=0, rtol=0)


if __name__ == "__main__":
    print("Benchmarking elementwise_add")
    print("============================")
    xnumel, ynumel = 32 * 1024, 32 * 1024
    A = torch.randn(xnumel, ynumel, device="cuda")
    B = torch.randn(xnumel, ynumel, device="cuda")
    C = torch.empty_like(A, device="cuda")

    XBLOCK = 64
    YBLOCK = 128
    num_load_buffers = 3
    num_store_buffers = 1
    num_warps = 4

    ms = triton.testing.do_bench(lambda: t4.elementwise_add_tma(  #
        A, B, C, XBLOCK, YBLOCK, num_load_buffers))
    print(f"elementwise_add_tma: {t3.get_throughput(ms, C):.2f} TB/s")

    ms = triton.testing.do_bench(lambda: elementwise_add_warp_specialized(  #
        A, B, C, XBLOCK, YBLOCK, num_load_buffers, num_store_buffers, num_warps))
    print(f"elementwise_add_warp_specialized: {t3.get_throughput(ms, C):.2f} TB/s")
    print()
```

在 NVIDIA **GB200** 上的实测结果如下：

| 内核实现 | 实测有效带宽（GB200） |
| :--- | :---: |
| `elementwise_add_tma`（`04-tma.py` 软件流水线） | **5.89 TB/s** |
| `elementwise_add_warp_specialized`（Warp 特化） | **5.98 TB/s** |

Warp 特化实现凭借硬件 Warp 调度器对延迟的动态隐藏，在 `04-tma.py` 软件流水线内核的基础上又榨取了额外的性能提升。虽然由于逐元素加法本身高度受限于显存带宽（Memory-Bandwidth Bound），绝对增益较为温和，但该实验清晰展示了 Warp 特化在更高效发射内存加载请求方面的能力。

---

## 从多波次占用率到 Warp 特化：在单内核内协同调度硬件资源

回顾前置教程，我们有时会刻意将内核设计为以大于 1 的占用率（Occupancy > 1）运行。这类策略常见于预期会发生停顿（Stall）或无法独自吃满 SM 全部资源的内核，本质上是依赖硬件 Warp 调度器去重叠同一 SM 上多个独立程序实例（CTA）的执行来隐藏延迟。

然而，驻留在同一 SM 上的多个独立程序彼此“不可见”——它们**无法协同规划对 SM 计算单元的使用，也无法共享片上存储资源**。而 **Warp 特化**的真正威力在于：它允许开发者在单个内核内部构建精密的协同调度流水线，最小化关键路径并最大化硬件利用率。换言之，**Warp 特化相当于把多个彼此协同的程序直接融合进了同一个内核之中**。

---

## 实战二：Blackwell Warp 特化持久化矩阵乘法（`tcgen05` GEMM）

延续上一篇教程（`07-persistence.py`）中尚未完成的 Blackwell 矩阵乘法优化任务，下面演示如何基于 `tcgen05` 构建一个 **Warp 特化持久化矩阵乘法（Warp-Specialized Persistent Matmul）** 内核。核心设计决策如下：

1. **保持相同的分块尺寸**：$\text{BLOCK}_M = 128,\; \text{BLOCK}_N = 256,\; \text{BLOCK}_K = 64$。
2. **争取 4 级操作数缓冲（`num_buffers = 4`）**：通过压减 Epilogue 阶段占用的共享内存空间，为 $A/B$ 环形缓冲区腾出足够的 SMEM 容量。
3. **双缓冲累加器（Double-Buffered Accumulator）**：在张量内存（Tensor Memory，TMEM）中分配 2 份累加器缓冲区，从而将当前 Tile 的 MMA 主循环与上一个 Tile 的 Epilogue 写回彻底重叠。
4. **Epilogue 子分块（Subtiling）**：正因为 Epilogue 与主循环完全重叠，我们可以将 Epilogue 沿 $N$ 维按因子 `SUBTILE_FACTOR = 4` 进行子分块（`acc_smem` 尺寸缩减至 `1/4`），从而在 SMEM 容量约束下顺利容纳 4 级输入缓冲。不过对于极小的 $K$ 值，采用“借用 B 缓冲区（Stealing B）”的策略可能仍然更优。

### 聚合参数类 `PartitionArgs` 与屏障计数器 `Counter`

为避免在多个分区函数之间冗长地传递十余个标量/描述符参数，我们利用 `@gluon.aggregate` 定义两个结构体辅助类：
- `PartitionArgs`：封装 TMA 描述符、SMEM/TMEM 缓冲区描述符、`mbarrier` 描述符以及编译期常量 `SUBTILE_FACTOR` 与 `num_warps`。
- `Counter`：封装环形缓冲区的槽位索引 `index`、同步相位 `phase` 以及槽位总数 `num_barriers`。其 `next(self, pred=True)` 方法带有 `@gluon.must_use_result` 装饰器，在每次推进时检查是否发生回绕（`rollover = incr == self.num_barriers`），若回绕则将索引归零并翻转相位（`self.phase ^ 1`）。

```python
# Helper class for passing arguments around partitions.
@gluon.aggregate
class PartitionArgs:
    a_desc: tma.tensor_descriptor
    b_desc: tma.tensor_descriptor
    c_desc: tma.tensor_descriptor
    a_bufs: gl.shared_memory_descriptor
    b_bufs: gl.shared_memory_descriptor
    load_empty_bars: gl.shared_memory_descriptor
    load_ready_bars: gl.shared_memory_descriptor
    acc_bufs: tensor_memory_descriptor
    acc_empty_bars: gl.shared_memory_descriptor
    acc_ready_bars: gl.shared_memory_descriptor
    SUBTILE_FACTOR: gl.constexpr
    num_warps: gl.constexpr


# Counter abstraction for tracking barrier index and phase.
@gluon.aggregate
class Counter:
    index: gl.tensor
    phase: gl.tensor
    num_barriers: gl.constexpr

    @gluon.jit
    def create(phase, num_barriers: gl.constexpr):
        return Counter(gl.to_tensor(0), gl.to_tensor(phase), num_barriers)

    @gluon.must_use_result
    @gluon.jit
    def next(self, pred=True):
        incr = self.index + gl.where(pred, 1, 0)
        rollover = incr == self.num_barriers
        index = gl.where(rollover, 0, incr)
        phase = gl.where(rollover, self.phase ^ 1, self.phase)
        return Counter(index, phase, self.num_barriers)
```

---

### 三大专职分区：TMA 加载、MMA 发射与子分块 Epilogue

该 Blackwell 持久化 GEMM 将整块 CTA 划分为三个高度解耦的分区，三者各自实例化相同的持久化调度器 `SchedulerImpl`（如 `GroupedPersistentTileScheduler`），从而对同一组输出 Tile 保持完全一致的遍历顺序：

1. **`matmul_load_partition`（工作分区，1 Warp / 24 Regs）**：
   - 初始化 `state = Counter.create(1, empty_bars.shape[0])`（初始等待相位为 1）。
   - 遍历所有分配给当前 SM 的输出 Tile，在内层 $K$ 循环中：等待 `load_empty_bars` 释放槽位 $\rightarrow$ 设置 `load_ready_bars` 预期字节数 $\rightarrow$ 发起 $A$ 与 $B$ 的异步 TMA 加载 $\rightarrow$ 推进 `state = state.next()`。
2. **`matmul_mma_partition`（工作分区，1 Warp / 24 Regs）**：
   - 同时维护两组计数器：`load_state`（消费 $A/B$ 缓冲区，初始相位 0）和 `acc_state`（生产 TMEM 累加器，初始相位 1）。
   - 每个输出 Tile 开始前，先等待 `acc_empty_bars` 确认当前 TMEM 累加器缓冲区已空闲，并置 `use_acc = False`（首轮覆写清零累加器）。
   - 内层 $K$ 循环中：等待 `load_ready_bars` 确认 $A/B$ 就绪 $\rightarrow$ 异步发射 `tcgen05_mma` $\rightarrow$ 通过 `tcgen05_commit(load_empty_bars.index(...))` 令硬件在读完该步 $A/B$ 操作数后异步通知加载分区复用槽位 $\rightarrow$ 推进 `load_state` 并置 `use_acc = True`。
   - 整个 $K$ 维归约结束后，调用 `tcgen05_commit(acc_ready_bars.index(...))` 异步提交当前累加器就绪信号，并推进 `acc_state`，立刻无缝切入下一个输出 Tile 的 MMA 发射。
3. **`matmul_epilogue_partition`（默认分区，4 Warps）与 `_split_n` 子分块辅助函数**：
   - `_split_n` 沿 $N$ 维递归对半切分张量（切分轮数为 $\log_2(\text{SUBTILE\_FACTOR})$）：通过 `reshape(M, 2, N // 2).permute(0, 2, 1).split()` 保证切分后的每个子张量在 $N$ 维上依然保持线程内连续映射（在当前内核配置 `BLOCK_M = 128` 且 `num_warps = 4` 下，所有 `BLOCK_N` 元素均连续映射到同一线程）。
   - 在 `matmul_epilogue_partition` 中，仅分配缩小 `SUBTILE_FACTOR` 倍的 `acc_smem`（形状 `[BLOCK_M, SPLIT_N]`）。
   - 等待 `acc_ready_bars` 就绪后，加载当前 TMEM 累加器并用 `_split_n` 拆分为 4 个子块。由于 `BLOCK_N = 256` 体积庞大，必须将 TMEM 加载与 SMEM 存储交织执行以避免寄存器溢出（Spilling）。
   - 在静态展开的 `for i in gl.static_range(len(accs))` 循环中：先执行 FP32 $\rightarrow$ FP16 类型转换（与 `tma.store_wait(pendings=0, deps=[acc_smem])` 重叠），将子块写入 `acc_smem`；在第 1 个子块（`i == 0`）写入 SMEM 后立即调用 `mbarrier.arrive(acc_empty_bars...)`（依赖 `ptxas` 后端完成 TMEM 加载与 SMEM 存储的交织调度），随后执行 `fence_async_shared()` 并发起 `tma.async_store` 写回全局内存的 `[off_m, off_n + SPLIT_N * i]` 偏移位置。
   - 外层循环结束后，等待最后一次在途 TMA 存储彻底完成（`tma.store_wait(pendings=0, deps=[acc_smem])`）。

```python
@gluon.jit
def matmul_load_partition(p, SchedulerImpl: gl.constexpr):
    BLOCK_M: gl.constexpr = p.a_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = p.b_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = p.a_desc.block_type.shape[1]
    K = p.a_desc.shape[1]

    empty_bars = p.load_empty_bars
    ready_bars = p.load_ready_bars
    state = Counter.create(1, empty_bars.shape[0])

    # Just loop over all tiles and issue loads.
    scheduler = SchedulerImpl.initialize(p.c_desc.shape[0], p.c_desc.shape[1], BLOCK_M, BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        for k in range(0, K, BLOCK_K):
            # Acquire buffers, issue loads, and complete them asynchronously.
            bar = ready_bars.index(state.index)
            mbarrier.wait(empty_bars.index(state.index), state.phase)
            mbarrier.expect(bar, p.a_desc.block_type.nbytes + p.b_desc.block_type.nbytes)
            tma.async_load(p.a_desc, [off_m, k], bar, p.a_bufs.index(state.index))
            tma.async_load(p.b_desc, [k, off_n], bar, p.b_bufs.index(state.index))
            state = state.next()


@gluon.jit
def matmul_mma_partition(p, SchedulerImpl: gl.constexpr):
    BLOCK_M: gl.constexpr = p.a_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = p.b_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = p.a_desc.block_type.shape[1]
    K = p.a_desc.shape[1]

    load_empty_bars = p.load_empty_bars
    load_ready_bars = p.load_ready_bars
    load_state = Counter.create(0, load_empty_bars.shape[0])

    acc_empty_bars = p.acc_empty_bars
    acc_ready_bars = p.acc_ready_bars
    acc_state = Counter.create(1, p.acc_empty_bars.shape[0])

    scheduler = SchedulerImpl.initialize(p.c_desc.shape[0], p.c_desc.shape[1], BLOCK_M, BLOCK_N)
    for _ in range(scheduler.get_num_tiles()):
        # Acquire the accumulator for the entire inner loop.
        mbarrier.wait(acc_empty_bars.index(acc_state.index), acc_state.phase)
        acc_buf = p.acc_bufs.index(acc_state.index)
        use_acc = False
        for k in range(0, K, BLOCK_K):
            # Acquire operands, issue MMA, and complete asynchronously.
            mbarrier.wait(load_ready_bars.index(load_state.index), load_state.phase)
            tcgen05_mma(p.a_bufs.index(load_state.index), p.b_bufs.index(load_state.index), acc_buf, use_acc=use_acc)
            tcgen05_commit(load_empty_bars.index(load_state.index))
            load_state = load_state.next()
            use_acc = True
        # Complete the accumulator asynchronously.
        tcgen05_commit(acc_ready_bars.index(acc_state.index))
        acc_state = acc_state.next()


# Helper for splitting a tensor along N. For our kernel, this only works for
# BLOCK_M=128 and num_warps=4, where all BLOCK_N elements are contiguously
# mapped to the same thread.
@gluon.jit
def _split_n(x, SUBTILE_FACTOR: gl.constexpr):
    split_count: gl.constexpr = SUBTILE_FACTOR.bit_length() - 1  # log2
    xs = (x, )
    for _ in gl.static_range(split_count):
        next_xs = ()
        for j in gl.static_range(len(xs)):
            x = xs[j]
            # Reshape to (M, 2, N//2) then permute so that tensor elements
            # remain contiguous along N.
            next_xs += x.reshape(x.shape[0], 2, x.shape[1] // 2).permute(0, 2, 1).split()
        xs = next_xs
    return xs


@gluon.jit
def matmul_epilogue_partition(p, SchedulerImpl: gl.constexpr):
    BLOCK_M: gl.constexpr = p.a_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = p.b_desc.block_type.shape[1]
    dtype: gl.constexpr = p.c_desc.dtype

    acc_empty_bars = p.acc_empty_bars
    acc_ready_bars = p.acc_ready_bars
    acc_state = Counter.create(0, p.acc_empty_bars.shape[0])
    SPLIT_N: gl.constexpr = BLOCK_N // p.SUBTILE_FACTOR
    acc_smem = gl.allocate_shared_memory(dtype, [BLOCK_M, SPLIT_N], p.c_desc.layout)

    scheduler = SchedulerImpl.initialize(p.c_desc.shape[0], p.c_desc.shape[1], BLOCK_M, BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N

        # Wait for the accumulator. Since BLOCK_N=256, we need to interleave
        # the TMEM loads with the SMEM stores to avoid spilling.
        mbarrier.wait(acc_ready_bars.index(acc_state.index), acc_state.phase)
        acc = p.acc_bufs.index(acc_state.index).load()

        accs = _split_n(acc, p.SUBTILE_FACTOR)
        for i in gl.static_range(len(accs)):
            acc = accs[i].to(dtype)
            tma.store_wait(pendings=0, deps=[acc_smem])  # overlap with downcast
            acc_smem.store(acc.to(dtype))
            # Arrive after the first SMEM store and rely on ptxas to interleave.
            if i == 0:
                mbarrier.arrive(acc_empty_bars.index(acc_state.index), count=1)
            fence_async_shared()
            tma.async_store(p.c_desc, [off_m, off_n + SPLIT_N * i], acc_smem)
        acc_state = acc_state.next()
    # Overlap the last store with the wait, then wait for the last store here.
    tma.store_wait(pendings=0, deps=[acc_smem])
```

---

### 持久化 GEMM 内核装配、宿主机启动器与基准测试

顶层内核 `matmul_warp_specialized_kernel` 分配并初始化：
- `num_buffers` 级共享内存操作数环形缓冲区（`a_bufs`、`b_bufs`）及配套的 `load_empty_bars` / `load_ready_bars`；
- 2 级 TMEM 累加器缓冲区（`allocate_tensor_memory(gl.float32, [2, BLOCK_M, BLOCK_N], tmem_layout)`）及配套的 `acc_empty_bars` / `acc_ready_bars`；
- 随后通过 `gl.warp_specialize` 启动默认分区 `matmul_epilogue_partition`（4 Warps）以及两个标量工作分区 `matmul_load_partition`（1 Warp / 24 Regs）和 `matmul_mma_partition`（1 Warp / 24 Regs）。

在宿主机侧 `matmul_warp_specialized` 中，特别注意 **`c_desc` 的块尺寸需按 `SUBTILE_FACTOR` 缩小为 `[BLOCK_M, BLOCK_N // SUBTILE_FACTOR]`**，以匹配子分块 Epilogue 的 TMA 写回粒度；同时网格大小设为 `min(num_sms, num_pid)` 以维持持久化单波次驻留：

```python
@gluon.jit
def matmul_warp_specialized_kernel(a_desc, b_desc, c_desc, SchedulerImpl: gl.constexpr, num_buffers: gl.constexpr,
                                   SUBTILE_FACTOR: gl.constexpr, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = a_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = b_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype

    a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
    load_empty_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    load_ready_bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(load_empty_bars.index(i), count=1)
        mbarrier.init(load_ready_bars.index(i), count=1)

    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_bufs = allocate_tensor_memory(gl.float32, [2, BLOCK_M, BLOCK_N], tmem_layout)
    acc_empty_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    acc_ready_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(acc_empty_bars.index(i), count=1)
        mbarrier.init(acc_ready_bars.index(i), count=1)

    p = PartitionArgs(a_desc, b_desc, c_desc, a_bufs, b_bufs, load_empty_bars, load_ready_bars, acc_bufs,
                      acc_empty_bars, acc_ready_bars, SUBTILE_FACTOR, num_warps)
    gl.warp_specialize([
        (matmul_epilogue_partition, (p, SchedulerImpl)),
        (matmul_load_partition, (p, SchedulerImpl)),
        (matmul_mma_partition, (p, SchedulerImpl)),
    ], [1, 1], [24, 24])


def matmul_warp_specialized(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, SUBTILE_FACTOR, num_warps, SchedulerImpl):
    M, N = C.shape

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)

    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    # Reduce the block size of the C tensor descriptor to account for the subtiled epilogue.
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N // SUBTILE_FACTOR], c_layout)

    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_pid = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_sms, num_pid), )
    matmul_warp_specialized_kernel[grid](a_desc, b_desc, c_desc, SchedulerImpl, num_buffers, SUBTILE_FACTOR,
                                         num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(208, 416, 304), (2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(128, 256, 64)])
@pytest.mark.parametrize("num_buffers", [2, 3, 4])
@pytest.mark.parametrize("SUBTILE_FACTOR", [4])
@pytest.mark.parametrize("num_warps", [4])
@pytest.mark.parametrize("SchedulerImpl", t7.schedulers)
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_matmul_warp_specialized(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, SUBTILE_FACTOR, num_warps,
                                 SchedulerImpl):
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    matmul_warp_specialized(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, SUBTILE_FACTOR, num_warps, SchedulerImpl)
    torch.testing.assert_close(A @ B, C, rtol=1e-3, atol=1e-1)


if __name__ == "__main__" and is_blackwell():
    print("Benchmarking matmul_warp_specialized")
    print("====================================")
    args = {
        "BLOCK_M": 128,
        "BLOCK_N": 256,
        "BLOCK_K": 64,
        "num_buffers": 4,
        "SUBTILE_FACTOR": 4,
        "num_warps": 4,
        "SchedulerImpl": t7.GroupedPersistentTileScheduler(8),
    }

    M, N = 8192, 8192
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    print("    K  warp-specialized    cublas")
    for K in [2**i for i in range(9, 15)]:
        as_flops = partial(t7.get_flops, M=M, N=N, K=K)
        A = torch.randn(M, K, device="cuda", dtype=torch.float16)
        B = torch.randn(K, N, device="cuda", dtype=torch.float16)
        BT = B.T.contiguous()
        r0 = as_flops(triton.testing.do_bench(lambda: matmul_warp_specialized(A, B, C, **args)))
        r1 = as_flops(triton.testing.do_bench(lambda: cublas.matmul(A, BT, C)))
        print(f"{K:>5} {r0:>17.2f} {r1:>9.2f}")
```

### Blackwell 实测性能对比（FP16 GEMM，$M = N = 8192$）

在 Blackwell GPU 上运行上述基准测试，得到与 cuBLAS 的实测算力对比（单位：TFLOPS）：

| $K$ | `warp-specialized`（TFLOPS） | `cublas`（TFLOPS） | 相对 cuBLAS 比例 |
| :---: | :---: | :---: | :---: |
| 512 | 1004.18 | 1191.77 | 84.3% |
| 1024 | 1182.61 | 1334.85 | 88.6% |
| 2048 | 1313.71 | 1400.35 | 93.8% |
| 4096 | 1317.58 | 1432.32 | 92.0% |
| 8192 | 1291.56 | 1301.11 | **99.3%** |
| 16384 | 1256.74 | 1335.24 | 94.1% |

性能大幅跃升！我们的 Warp 特化持久化矩阵乘法内核现在已经具备与 cuBLAS 相当的强劲竞争力（在 $K=8192$ 处已逼近 cuBLAS 的 $99.3\%$）。在后续教程 `14-multicta.py` 中，我们将进一步展示如何结合 **Multi-CTA（Cluster 协作）** 与若干进阶技巧，在更广泛的矩阵形状范围内稳定超越 cuBLAS。
