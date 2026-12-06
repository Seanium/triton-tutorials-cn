截至目前，我们编写的所有内核都遵循“一个程序实例（Program）处理一个工作分块（Block of Work）”的模式，并通过启动网格（Grid）维度覆盖全部计算任务。这种模式会生成大量程序实例，并依赖 GPU 硬件调度器将其分发到各个流多处理器（SM）上，其主要优势在于 GPU 能够在不同 SM 之间实现动态负载均衡（Dynamic Load Balancing）。

然而，这种传统模式存在显著缺陷：硬件调度器本身会引入调度开销；GPU 对内核的全局内存访存模式一无所知；更重要的是，它**阻碍了不同工作分块之间的指令与访存重叠（Overlap）**——在占用率（Occupancy）为 1 时，GPU 必须等待当前内核实例完全退出后，才会向同一 SM 派发下一个工作分块。

**持久化内核（Persistent Kernels）**是一种将多个工作分块分配给单个程序实例的技术：每个程序实例会“常驻（Persist）”在 GPU 上，循环处理其被分配的所有分块，直到全部任务完成。工作分配通常采用静态调度策略，不过借助更高级的技术或硬件特性（例如 Blackwell 上的 Cluster Launch Control），同样可以实现动态调度。

在本教程中，我们将通过实现一个持久化矩阵乘法（Persistent Matmul）来系统探索持久化内核技术，并进一步展示如何跨越持久化外层循环实施**跨分块软件流水线（Cross-Tile Software Pipelining）**，以实现更高程度的重叠执行与计算吞吐量。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/07-persistence.py`，完整保留全部 850 行官方 Python/Gluon 可运行代码，并对所有文档字符串、正文讲解、基准测试结果与源码注释进行逐段中文精译与结构化整理。

---

## 环境导入与基础工具（Imports & Utilities）

我们首先导入 PyTorch、Triton 与 Gluon 核心模块，分别引入 Hopper（SM90）的 TMA / `mbarrier` / WGMMA 原语以及 Blackwell（SM100）的 Tensor Memory（TMEM）与 `tcgen05` 原语；同时初始化 cuBLASLt 句柄用于性能基线对比，复用第 05 讲（`05-wgmma`）中的布局选择辅助函数，并定义硬件架构校验与吞吐量（TFLOPS/s）换算函数。

```python
import itertools
import pytest
import torch
import triton
import importlib
import sys
from functools import partial
from typing import Union
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    tma,
    mbarrier,
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_wait,
    warpgroup_mma_accumulator,
)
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

t5 = importlib.import_module("05-wgmma")


def is_hopper_or_newer():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] >= 9


if __name__ == "__main__" and not is_hopper_or_newer():
    raise RuntimeError("This tutorial requires Hopper or newer NVIDIA GPU")

profiling_with_ncu = len(sys.argv) > 1 and sys.argv[1] == "profile"


def get_flops(ms, M, N, K):
    flops = 2 * M * N * K
    return flops * 1e-12 / (ms * 1e-3)
```

---

## 跨代 Tensor Core 统一抽象：`WGMMA` 与 `MMAv5`

在前两讲教程中，我们分别介绍了 NVIDIA Hopper 与 Blackwell 架构的 Tensor Core 矩阵乘加操作。为了提升本教程的通用性，并展示 Gluon 的高级元编程特性，我们将在这两套 Tensor Core 原语之上构建一层统一的面向对象抽象，使同一个持久化矩阵乘法内核能够同时运行在 Hopper 与 Blackwell 上。

我们可以利用 `@gluon.aggregate` 定义包含矩阵乘法状态（Accumulator、屏障、计数器等）的聚合类。我们将统一 MMA 封装器的接口设计为贴近 Hopper WGMMA 的风格，因为两者之中 WGMMA 的约束更为严格。

```python
# MMA wrapper for WGMMA, which maps directly to the WGMMA functions.
@gluon.aggregate
class WGMMA:
    acc: Union[warpgroup_mma_accumulator, gl.tensor]
    use_acc: gl.tensor

    @gluon.jit
    def initialize(dtype: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, num_warps: gl.constexpr):
        mma_layout: gl.constexpr = t5.pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps)
        acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=mma_layout)
        return WGMMA(acc, gl.to_tensor(False))

    @gluon.jit
    def issue_async_mma(self, a, b):
        acc = warpgroup_mma(a, b, self.acc, is_async=True, use_acc=self.use_acc)
        # Note that aggregates don't support in-place mutation, so we need to
        # return a new instance and re-assign it at the callsite.
        return WGMMA(acc, gl.to_tensor(True))

    @gluon.jit
    def wait_num_outstanding(self, num_outstanding: gl.constexpr):
        acc = warpgroup_mma_wait(num_outstanding, (self.acc, ))
        return WGMMA(acc, self.use_acc)

    # Take the result and reset the accumulator.
    @gluon.jit
    def take_result(self, splitn: gl.constexpr = False):
        return self.acc, WGMMA(self.acc, gl.to_tensor(False))


# MMA wrapper for tcgen05. In order to implement `wait_num_outstanding`, we
# need to allocate barriers and keep track of how many MMAs have been issued.
# State will be tracked with an accumulator.
@gluon.aggregate
class MMAv5:
    use_acc: gl.tensor
    acc_tmem: tensor_memory_descriptor
    bar: gl.shared_memory_descriptor
    counter: gl.tensor

    @gluon.jit
    def initialize(dtype: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, num_warps: gl.constexpr):
        layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
        acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], layout)
        bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar, count=1)
        return MMAv5(gl.to_tensor(False), acc_tmem, bar, gl.to_tensor(0))

    @gluon.jit
    def issue_async_mma(self, a, b):
        tcgen05_mma(a, b, self.acc_tmem, use_acc=self.use_acc)
        tcgen05_commit(self.bar)
        return MMAv5(gl.to_tensor(True), self.acc_tmem, self.bar, self.counter + 1)

    @gluon.jit
    def wait_num_outstanding(self, num_outstanding: gl.constexpr):
        mbarrier.wait(self.bar, (self.counter - 1 - num_outstanding) & 1)
        return self

    @gluon.jit
    def take_result(self, splitn: gl.constexpr = False):
        next = MMAv5(gl.to_tensor(False), self.acc_tmem, self.bar, self.counter)
        if splitn:
            layout: gl.constexpr = self.acc_tmem.get_reg_layout(instr_variant="32x32b_splitn")
            return self.acc_tmem.load(layout), next
        else:
            return self.acc_tmem.load(), next


def select_mma_impl():
    if torch.cuda.get_device_capability()[0] == 9:
        return WGMMA
    elif torch.cuda.get_device_capability()[0] == 10:
        return MMAv5
    else:
        return None
```

### 抽象层关键实现注释精译

| 类 / 方法 | 架构映射与语义说明 |
| :--- | :--- |
| `WGMMA` | 面向 Hopper 的 WGMMA 封装器，直接映射到 `warpgroup_mma` 与 `warpgroup_mma_wait`。通过 `use_acc` 布尔标志控制首轮迭代覆盖清零（`False`）与后续迭代累加（`True`）。**注意**：`@gluon.aggregate` 不支持原地修改（In-place Mutation），因此每次状态变更必须构造并返回新实例，在调用处重新赋值。 |
| `WGMMA.take_result` | 提取寄存器中的累加结果 `self.acc`，并将 `use_acc` 重置为 `False`，为持久化内核处理下一个输出分块（Tile）做好准备（无需重新分配或显式清零寄存器）。 |
| `MMAv5` | 面向 Blackwell `tcgen05` 的封装器。为实现 `wait_num_outstanding` 语义，必须在共享内存中分配一个 `mbarrier`（`bar`），并维护单调递增计数器 `counter` 记录已发射的 MMA 次数。 |
| `MMAv5.initialize` | 按 `TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)` 在 Blackwell Tensor Memory（TMEM）中分配 FP32 累加器描述符 `acc_tmem`，初始化到达计数为 1 的 `mbarrier`，并将 `counter` 置 `0`。 |
| `MMAv5.issue_async_mma` | 发射异步 `tcgen05_mma`，紧接着调用 `tcgen05_commit(self.bar)` 将完成通知绑定到 `bar`，并返回 `use_acc=True`、`counter + 1` 的新状态。 |
| `MMAv5.wait_num_outstanding` | 等待相位为 `(self.counter - 1 - num_outstanding) & 1` 的 `mbarrier`，确保未完成的 MMA 数量不超过 `num_outstanding`。 |
| `MMAv5.take_result` | 重置 `use_acc=False` 并从 TMEM 将累加结果加载到寄存器；若开启 `splitn=True`，则使用 `32x32b_splitn` 指令变体的寄存器布局加载，以便后续沿 $N$ 维切分写回共享内存。 |

---

## 基线实现：非持久化流水线矩阵乘法（Non-Persistent Pipelined Matmul）

下面我们通过实现一个同时对 **TMA 加载**与 **MMA 计算**进行流水线化的矩阵乘法来验证上述抽象层。通过至少分配两个操作数缓冲区（`num_buffers >= 2`），我们能够实现 TMA 异步加载与异步 MMA 的并发重叠；这也会为后续持久化内核带来更多可重叠的流水阶段。

我们将内核拆分为可在不同实现之间复用的模块化组件：`issue_loads` 与 `issue_mma`。

```python
@gluon.jit
def issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers: gl.constexpr, pred=True):
    index = producer % num_buffers
    producer += 1
    bar = bars.index(index)
    mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes, pred=pred)
    tma.async_load(a_desc, [off_m, k], bar, a_bufs.index(index), pred)
    tma.async_load(b_desc, [k, off_n], bar, b_bufs.index(index), pred)
    return producer


@gluon.jit
def issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers: gl.constexpr):
    index = consumer % num_buffers
    phase = consumer // num_buffers & 1
    consumer += 1
    mbarrier.wait(bars.index(index), phase)
    mma = mma.wait_num_outstanding(0)
    mma = mma.issue_async_mma(a_bufs.index(index), b_bufs.index(index))
    return consumer, mma


@gluon.jit
def matmul_pipelined_kernel(a_desc, b_desc, c_desc, MMAImpl: gl.constexpr, num_buffers: gl.constexpr,
                            num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    gl.static_assert(num_buffers >= 2, "expected at least 2 buffers")
    a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    # Separate producer and consumer indices, to support more than 2 buffers.
    producer = 0
    consumer = 0

    pid_m = gl.program_id(axis=0)
    pid_n = gl.program_id(axis=1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    # Use our MMA abstraction!
    mma = MMAImpl.initialize(dtype, BLOCK_M, BLOCK_N, num_warps)

    # Prefetch at most num_buffers-2 loads to allow the MMA to overlap.
    for k in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
        producer = issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)

    for k in range(BLOCK_K * (num_buffers - 2), K, BLOCK_K):
        producer = issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)
        consumer, mma = issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

    for _ in gl.static_range(num_buffers - 2):
        consumer, mma = issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

    mma = mma.wait_num_outstanding(0)
    c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
    c, mma = mma.take_result()
    c_smem.store(c.to(dtype))
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], c_smem)
    tma.store_wait(pendings=0, deps=[c_smem])


def matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps):
    MMAImpl = select_mma_impl()
    M, N = C.shape

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_pipelined_kernel[grid](a_desc, b_desc, c_desc, MMAImpl, num_buffers, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(128, 256, 64)])
@pytest.mark.parametrize("num_buffers", [2, 3, 4])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_pipelined_matmul(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps):
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps)
    torch.testing.assert_close(A @ B, C, rtol=1e-3, atol=1e-1)
```

### 基线内核性能测试

对于本内核而言，最优的分块尺寸为 `BLOCK_M=128` 与 `BLOCK_N=256`，这在 Blackwell 与 Hopper 上均对应最大单指令形状。不过在 Hopper 上，为了在寄存器堆中容纳完整的 FP32 累加器，我们需要配置 `num_warps=8`（而在 Blackwell 上累加器位于专用的 Tensor Memory，因此 4 个 warp 即可满足需求）。

```python
if __name__ == "__main__":
    M, N, K = 8192, 8192, 16 * 1024
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)

if __name__ == "__main__" and not profiling_with_ncu:
    BLOCK_M = 128
    BLOCK_N = 256
    is_hopper = torch.cuda.get_device_capability()[0] == 9
    warps = [8] if is_hopper else [4, 8]
    print("Benchmarking pipelined matmul")
    print("=============================")
    print(f"BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}")
    print("BLOCK_K num_buffers num_warps tflops/s")
    for (BLOCK_K, num_buffers), num_warps in itertools.product([(128, 2), (64, 3), (64, 4)], warps):
        print(f"{BLOCK_K:>7} {num_buffers:>11} {num_warps:>9}", end=" ")
        fn = lambda: matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps)
        ms = triton.testing.do_bench_cudagraph(fn)
        print(f"{get_flops(ms, M, N, K):8.2f}")
    print()
```

官方实测性能结果如下（单位：TFLOPS/s，$M=8192, N=8192, K=16384$）：

| `BLOCK_K` | `num_buffers` | `num_warps` | Blackwell (TFLOPS/s) | Hopper (TFLOPS/s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 4 | 735.96 | — |
| 128 | 2 | 8 | 697.97 | 489.26 |
| 64 | 3 | 4 | 1054.00 | — |
| 64 | 3 | 8 | 973.94 | **673.67** |
| 64 | 4 | 4 | **1175.70** | — |
| 64 | 4 | 8 | 1072.83 | 669.16 |

**结果解读**：Blackwell 上的性能与前几讲教程的表现一致，而在 Hopper 上则获得了显著提升。在 Hopper 上，性能在 `num_buffers=3` 时即趋于平台期；而在 Blackwell 上，`num_buffers=4` 依然带来明显收益。这表明从 Hopper 到 Blackwell，MMA 计算吞吐量相对于内存/TMA 吞吐量的比值进一步提高，需要更深的流水线缓冲区来隐藏访存延迟。值得注意的是，上述内核的占用率（Occupancy）均为 1（即每个 SM 同时仅驻留 1 个 CTA）。

---

## 基础持久化矩阵乘法与 `PersistentTileScheduler`

要将上述内核改造为持久化内核，我们只需在内核外围包裹一层外层循环，迭代处理分配给当前程序实例的各个输出分块（Output Tiles）。

我们先定义一个分块调度器（Tile Scheduler）抽象，以便后续灵活切换调度策略；这里从最基础的静态连续分块调度器 `PersistentTileScheduler` 开始（原文说明中称其为基础行主序分块调度器，具体实现 `get_tile` 按 $M$ 维优先反线性化分块索引）。

```python
@gluon.aggregate
class PersistentTileScheduler:
    pid_start: gl.tensor
    pid_end: gl.tensor
    num_pid_m: gl.tensor

    @gluon.jit
    def initialize(M, N, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
        kernel_id = gl.program_id(axis=0)
        num_kernels = gl.num_programs(axis=0)
        num_pid_m = gl.cdiv(M, BLOCK_M)
        num_pid_n = gl.cdiv(N, BLOCK_N)
        num_pid = num_pid_m * num_pid_n
        pid_per_kernel = gl.cdiv(num_pid, num_kernels)
        pid_start = kernel_id * pid_per_kernel
        pid_end = min(pid_start + pid_per_kernel, num_pid)
        return PersistentTileScheduler(pid_start, pid_end, num_pid_m)

    @gluon.jit
    def get_num_tiles(self):
        return self.pid_end - self.pid_start

    @gluon.jit
    def get_tile(self, idx):
        # Delinearize the tile ID along M.
        pid = self.pid_start + idx
        pid_m = pid % self.num_pid_m
        pid_n = pid // self.num_pid_m
        return pid_m, pid_n
```

我们可以直接在外层套上循环将整个内核变为持久化内核，同时**跨分块复用 TMA 屏障（`bars`）、生产者/消费者指针（`producer`/`consumer`）以及 MMA 抽象状态（`mma`）**。需要特别注意的是，我们必须将操作数缓冲区 `a_bufs` 与 `b_bufs` 的作用域限定在内层循环体内，使共享内存分配器能够识别出它们的活跃周期（Live Ranges）与收尾阶段 TMA 写回缓冲区 `c_smem` 互不相交，从而允许编译器安全复用同一块共享内存空间。

```python
@gluon.jit
def persistent_matmul_kernel(a_desc, b_desc, c_desc, MMAImpl: gl.constexpr, SchedulerImpl: gl.constexpr,
                             num_buffers: gl.constexpr, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    # Producer and consumer indices.
    producer = 0
    consumer = 0

    mma = MMAImpl.initialize(dtype, BLOCK_M, BLOCK_N, num_warps)
    scheduler = SchedulerImpl.initialize(c_desc.shape[0], c_desc.shape[1], BLOCK_M, BLOCK_N)
    for idx in range(scheduler.get_num_tiles()):
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N

        a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
        b_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
        for k in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
            producer = issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)

        for k in range(BLOCK_K * (num_buffers - 2), K, BLOCK_K):
            producer = issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)
            consumer, mma = issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

        for _ in gl.static_range(num_buffers - 2):
            consumer, mma = issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

        mma = mma.wait_num_outstanding(0)
        c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
        c, mma = mma.take_result()
        c_smem.store(c.to(dtype))
        fence_async_shared()
        tma.async_store(c_desc, [off_m, off_n], c_smem)
        tma.store_wait(pendings=0, deps=[c_smem])


def persistent_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps, SchedulerImpl):
    M, N = C.shape
    MMAImpl = select_mma_impl()

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_pid = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_sms, num_pid), )
    persistent_matmul_kernel[grid](a_desc, b_desc, c_desc, MMAImpl, SchedulerImpl, num_buffers, num_warps=num_warps)


schedulers = [PersistentTileScheduler]


@pytest.mark.parametrize("M, N, K", [(2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(128, 256, 64)])
@pytest.mark.parametrize("num_buffers", [2, 3, 4])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.parametrize("SchedulerImpl", schedulers)
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_persistent_matmul(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps, SchedulerImpl):
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    persistent_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps, SchedulerImpl)
    torch.testing.assert_close(A @ B, C, rtol=1e-3, atol=1e-1)


if __name__ == "__main__" and not profiling_with_ncu:
    print("Benchmarking persistent matmul")
    print("==============================")
    print(f"BLOCK_M={BLOCK_M} BLOCK_N={BLOCK_N}")
    print("BLOCK_K num_buffers num_warps tflops/s")
    for (BLOCK_K, num_buffers), num_warps in itertools.product([(128, 2), (64, 3), (64, 4)], warps):
        print(f"{BLOCK_K:>7} {num_buffers:>11} {num_warps:>9}", end=" ")
        fn = lambda: persistent_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps,
                                       PersistentTileScheduler)
        ms = triton.testing.do_bench_cudagraph(fn)
        print(f"{get_flops(ms, M, N, K):8.2f}")
    print()
```

### 持久化基线性能与 Nsight Compute（`ncu`）剖析

官方实测性能结果如下（单位：TFLOPS/s）：

| `BLOCK_K` | `num_buffers` | `num_warps` | Blackwell (TFLOPS/s) | Hopper (TFLOPS/s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2 | 4 | 712.25 | — |
| 128 | 2 | 8 | 686.64 | 502.84 |
| 64 | 3 | 4 | 1032.16 | — |
| 64 | 3 | 8 | 938.81 | 661.11 |
| 64 | 4 | 4 | 1142.26 | — |
| 64 | 4 | 8 | 1071.46 | 658.84 |

可以看到，Hopper 内核在 `BLOCK_K=128, num_buffers=2` 下有小幅提升，但 Blackwell 内核整体吞吐量反而略有下降。为了定位瓶颈，我们在命令行传入 `profile` 参数，使用 Nsight Compute（`ncu`）在 Blackwell 上分别采集两个内核单次执行的详细性能画像：

```python
if __name__ == "__main__" and profiling_with_ncu:
    matmul_pipelined(A, B, C, 128, 256, 64, 4, 4)
    persistent_matmul(A, B, C, 128, 256, 64, 4, 4, PersistentTileScheduler)
```

持久化内核变慢的原因通常有多个方面。首先是**负载不均衡（Load Imbalance）**：这既可能源于静态分配本身未能将任务均匀拆分，也可能源于运行时漂移（Runtime Drift）——例如某些 SM 上的 TMA 访存延迟略高，而静态分块调度器无法像硬件动态调度器那样在运行时自动补偿。

另一个我们重点怀疑的因素是**全局内存访存模式（Global Memory Access Pattern）**。通过 `ncu` 采集 L2 缓存命中率，我们得到如下对比数据：

```bash
ncu --set full -o pipelined  --kernel-name matmul_pipelined_kernel  python 07-persistence.py profile
ncu --set full -o persistent --kernel-name persistent_matmul_kernel python 07-persistence.py profile
ncu --import  pipelined.ncu-rep | grep "L2 Hit Rate"
    L2 Hit Rate                            %        61.11
ncu --import persistent.ncu-rep | grep "L2 Hit Rate"
    L2 Hit Rate                            %        52.93
```

结果显示，基础持久化内核的 L2 命中率低了接近 10 个百分点（52.93% 对比 61.11%）！我们可以通过沿列方向对输出分块执行“**超分组（Super-Grouping / L2 Swizzle）**”来提升 L2 缓存局部性（详细原理参见第 03 讲 `03-matrix-multiplication.py`）。下面我们将这一策略封装为新的分块调度器。

---

## L2 缓存感知的分组调度器：`GroupedPersistentTileScheduler`

我们利用 Python 闭包与 `gl.constexpr` 捕获机制构造参数化的调度器工厂（类似 C++ 模板）。与 `PersistentTileScheduler` 将连续区间切给单个 SM 不同，`GroupedPersistentTileScheduler` 同时采用**跨 SM 轮询步进（`tile_id = start_pid + idx * num_programs`）**与**宽度为 `GROUP_SIZE_M` 的行组重排（Swizzle）**，使同一时刻并行活跃的所有 SM 尽可能共享相同的 $A$ 矩阵行带与 $B$ 矩阵列带。

```python
def GroupedPersistentTileScheduler(GROUP_SIZE_M):
    # Bind this as a constexpr so it can be captured.
    GROUP_SIZE_M = gl.constexpr(GROUP_SIZE_M)

    # Like C++ templates!
    @gluon.aggregate
    class GroupedPersistentTileSchedulerImpl:
        start_pid: gl.tensor
        num_pid_m: gl.tensor
        num_pid_in_group: gl.tensor
        num_pid: gl.tensor

        @gluon.jit
        def initialize(M, N, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
            start_pid = gl.program_id(axis=0)
            num_pid_m = gl.cdiv(M, BLOCK_M)
            num_pid_n = gl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_SIZE_M * num_pid_n
            num_pid = num_pid_m * num_pid_n
            return GroupedPersistentTileSchedulerImpl(start_pid, num_pid_m, num_pid_in_group, num_pid)

        @gluon.jit
        def get_num_tiles(self):
            return gl.cdiv(self.num_pid - self.start_pid, gl.num_programs(axis=0))

        @gluon.jit
        def get_tile(self, idx):
            tile_id = self.start_pid + idx * gl.num_programs(axis=0)
            group_id = tile_id // self.num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            group_size_m = min(self.num_pid_m - first_pid_m, GROUP_SIZE_M)
            pid_m = first_pid_m + (tile_id % group_size_m)
            pid_n = (tile_id % self.num_pid_in_group) // group_size_m
            return pid_m, pid_n

    GroupedPersistentTileSchedulerImpl.__name__ = f"GroupedPersistentTileScheduler({GROUP_SIZE_M.value})"
    return GroupedPersistentTileSchedulerImpl


# Add this to the testsuite.
schedulers += [GroupedPersistentTileScheduler(1), GroupedPersistentTileScheduler(8)]

if __name__ == "__main__" and not profiling_with_ncu:
    num_warps = 8 if is_hopper else 4
    num_buffers = 3 if is_hopper else 4
    print("Benchmarking grouped scheduler")
    print("=============================")
    print(f"BLOCK_M={BLOCK_M} BLOCK_N={BLOCK_N} BLOCK_K={BLOCK_K}")
    print(f"num_buffers={num_buffers} num_warps={num_warps}")
    print("GROUP_SIZE_M tflops/s")
    for GROUP_SIZE_M in [1, 2, 4, 6, 8]:
        print(f"{GROUP_SIZE_M:>12}", end=" ")
        fn = lambda: persistent_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps,
                                       GroupedPersistentTileScheduler(GROUP_SIZE_M))
        ms = triton.testing.do_bench_cudagraph(fn)
        print(f"{get_flops(ms, M, N, K):8.2f}")
    print()
```

### 分组调度器性能对比

| `GROUP_SIZE_M` | Blackwell (TFLOPS/s) | Hopper (TFLOPS/s) |
| ---: | ---: | ---: |
| 1 | 1025.11 | 649.09 |
| 2 | 1050.43 | 651.32 |
| 4 | 1032.71 | 655.51 |
| 6 | 1057.27 | 652.39 |
| 8 | **1179.94** | 648.42 |

**结果解读**：

- 在 **Blackwell** 上，当 `GROUP_SIZE_M=8` 时，我们成功恢复并略微超越了非持久化基线的性能（1179.94 TFLOPS/s）。事实上，使用 `ncu` 观测可见此时 L2 缓存命中率已跃升至 **70%**，这也说明在调度策略上仍有进一步优化的空间。
- 在 **Hopper** 上，采用该分组调度器后性能反而有所下降。原因在于 Hopper 上基础持久化内核的 L2 命中率本身就已高达 **86%**（非持久化内核为 **89%**），分组调度器未能进一步提升 L2 命中率，反而加大了负载不均衡的影响。

---

## 跨外层循环软件流水线与 `STEALB` 共享内存借用技术

跨外层持久化循环进行软件流水线化（Outer-Loop Pipelining），对较小 $K$ 维度规模的收益更为显著——因为 $K$ 越小时，收尾阶段（Epilogue）在总执行时间中所占的比例越大。我们可以通过**旋转（Rotate）`tma.store_wait` 的等待时机**，将当前输出分块的 TMA 写回操作与下一个输出分块的 TMA 加载和 MMA 计算完全重叠。

然而，这样做会导致 TMA 写回缓冲区 `c_smem` 的活跃生命周期与操作数缓冲区 `a_bufs`/`b_bufs` 发生重叠，从而把最大可用的 `num_buffers` 从 4 压低到 3。对于 Hopper 而言，3 个缓冲区完全足够；但对于 Blackwell，缓冲区降至 3 会直接损害吞吐量。对此有三种解决思路：

1. **改用 `gl.store` 直接写回全局内存**：虽然写回指令本身不占共享内存，但它无法像 TMA 那样异步流水线化；更关键的是，从累加器布局转换到写回布局本身仍然需要共享内存。
2. **将 TMA 写回拆分为多个小步**：虽然可以使用更小的中间缓冲区，但只有最后一步能够与下一分块重叠，降低了整体重叠度。
3. **借用（Steal）操作数 $B$ 的缓冲区（`STEALB`）**：当 `(BLOCK_M, BLOCK_N, BLOCK_K) = (128, 256, 64)` 时，单个 $B$ 缓冲区（`64 × 256` FP16 = 32 KB）恰好是输出累加器（`128 × 256` FP16 = 64 KB）的一半大小。此时 SMEM 仍有足够余量将 $B$ 缓冲区数量扩展到 **5 个**（`num_buffers + STEALB`），即便内层主循环每次只活跃使用其中 4 个，我们也能在收尾阶段安全地“借用”紧邻的 2 个 $B$ 缓冲区来承载分块后的 TMA 写回！

为此，我们先派生支持 `stealb` 双模取余索引的 `issue_loads_stealb` 与 `issue_mma_stealb`，随后构建完整的跨分块流水线持久化内核 `persistent_matmul_pipelined_kernel`。

```python
# Forked versions of issue_loads and issue_mma that support `stealb`.
@gluon.jit
def issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, stealb: gl.constexpr,
                       num_buffers: gl.constexpr, pred=True):
    index = producer % num_buffers
    b_index = producer % (num_buffers + stealb)
    producer += 1
    bar = bars.index(index)
    mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes, pred=pred)
    tma.async_load(a_desc, [off_m, k], bar, a_bufs.index(index), pred)
    tma.async_load(b_desc, [k, off_n], bar, b_bufs.index(b_index), pred)
    return producer


@gluon.jit
def issue_mma_stealb(consumer, mma, bars, a_bufs, b_bufs, stealb: gl.constexpr, num_buffers: gl.constexpr):
    index = consumer % num_buffers
    b_index = consumer % (num_buffers + stealb)
    phase = consumer // num_buffers & 1
    consumer += 1
    mbarrier.wait(bars.index(index), phase)
    mma = mma.wait_num_outstanding(0)
    mma = mma.issue_async_mma(a_bufs.index(index), b_bufs.index(b_index))
    return consumer, mma


@gluon.jit
def persistent_matmul_pipelined_kernel(a_desc, b_desc, c_desc, c_half_desc, MMAImpl: gl.constexpr,
                                       SchedulerImpl: gl.constexpr, num_buffers: gl.constexpr, STEALB: gl.constexpr,
                                       num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    # All buffers share the same liverange.
    gl.static_assert(num_buffers >= 3, "expected at least 3 buffers")
    a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
    # Add an extra B buffer when stealing.
    b_bufs = gl.allocate_shared_memory(dtype, [num_buffers + STEALB] + b_desc.block_type.shape, b_desc.layout)
    if not STEALB:
        c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
    else:
        gl.static_assert(BLOCK_M == BLOCK_K or BLOCK_M == 2 * BLOCK_K,
                         "expected one or two B tiles to cover the epilogue tile")
    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    producer = 0
    consumer = 0

    mma = MMAImpl.initialize(dtype, BLOCK_M, BLOCK_N, num_warps)
    scheduler = SchedulerImpl.initialize(c_desc.shape[0], c_desc.shape[1], BLOCK_M, BLOCK_N)
    num_tiles = scheduler.get_num_tiles()

    # Peeled inner loop prologue.
    idx = 0
    pid_m, pid_n = scheduler.get_tile(idx)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
        producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, ki, bars, a_bufs, b_bufs, STEALB,
                                      num_buffers)
    k = BLOCK_K * (num_buffers - 2)
    producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, STEALB, num_buffers)

    for _ in range(num_tiles):
        consumer, mma = issue_mma_stealb(consumer, mma, bars, a_bufs, b_bufs, STEALB, num_buffers)
        if STEALB:
            # Wait for the epilogue before the first TMA load.
            tma.store_wait(pendings=0, deps=[b_bufs])
        for k in range(BLOCK_K * (num_buffers - 1), K, BLOCK_K):
            producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, STEALB,
                                          num_buffers)
            consumer, mma = issue_mma_stealb(consumer, mma, bars, a_bufs, b_bufs, STEALB, num_buffers)

        epilogue_off_m = off_m
        epilogue_off_n = off_n

        # Peel the next prologue and fuse it with the pipeline drain loop.
        idx += 1
        pid_m, pid_n = scheduler.get_tile(idx)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N
        # Predicate the peeled prologue instead of using a conditional.
        pred = idx < num_tiles
        for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
            producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, ki, bars, a_bufs, b_bufs, STEALB,
                                          num_buffers, pred)
            consumer, mma = issue_mma_stealb(consumer, mma, bars, a_bufs, b_bufs, STEALB, num_buffers)
        k = BLOCK_K * (num_buffers - 2)
        producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, STEALB,
                                      num_buffers)

        mma = mma.wait_num_outstanding(0)
        use_split_n_load: gl.constexpr = STEALB and BLOCK_M != BLOCK_K
        c, mma = mma.take_result(splitn=use_split_n_load)
        c = c.to(dtype)
        if not STEALB:
            c_buf = c_smem
            tma.store_wait(pendings=0, deps=[c_buf])
            c_buf.store(c)
            fence_async_shared()
            tma.async_store(c_desc, [epilogue_off_m, epilogue_off_n], c_buf)
        elif BLOCK_M == BLOCK_K:
            c_buf = b_bufs.index(producer % (num_buffers + STEALB))
            c_buf.store(c)
            fence_async_shared()
            tma.async_store(c_desc, [epilogue_off_m, epilogue_off_n], c_buf)
        else:
            # Steal the next 2 B buffers for the epilogue.
            c0, c1 = c.reshape((BLOCK_M, 2, BLOCK_N // 2)).permute(0, 2, 1).split()
            c0_buf = b_bufs.index(producer % (num_buffers + STEALB)).reinterpret(shape=c_half_desc.block_type.shape,
                                                                                 layout=c_half_desc.layout)
            c1_buf = b_bufs.index(
                (producer + 1) % (num_buffers + STEALB)).reinterpret(shape=c_half_desc.block_type.shape,
                                                                     layout=c_half_desc.layout)
            c0_buf.store(c0)
            c1_buf.store(c1)
            fence_async_shared()
            tma.async_store(c_half_desc, [epilogue_off_m, epilogue_off_n], c0_buf)
            tma.async_store(c_half_desc, [epilogue_off_m, epilogue_off_n + BLOCK_N // 2], c1_buf)
    tma.store_wait(pendings=0, deps=[b_bufs if STEALB else c_smem])


def persistent_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps, SchedulerImpl):
    M, N = C.shape
    MMAImpl = select_mma_impl()

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    c_half_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N // 2], gl.float16)

    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)
    c_half_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N // 2], c_half_layout)

    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    num_pid = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    grid = (min(num_sms, num_pid), )
    stealb = num_buffers == 4
    persistent_matmul_pipelined_kernel[grid](a_desc, b_desc, c_desc, c_half_desc, MMAImpl, SchedulerImpl, num_buffers,
                                             STEALB=stealb, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(208, 416, 304), (2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(64, 64, 64), (128, 256, 64)])
@pytest.mark.parametrize("num_buffers", [3, 4])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.parametrize("SchedulerImpl", schedulers)
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_persistent_matmul_pipelined(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps, SchedulerImpl):
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    persistent_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_buffers, num_warps, SchedulerImpl)
    torch.testing.assert_close(A @ B, C, rtol=1e-3, atol=1e-1)
```

### 跨分块流水线内核关键注释精译

1. **统一生命周期与 `STEALB` 扩展**：所有共享内存缓冲区都在外层循环前分配，共享整个内核的生命周期；当 `STEALB=True`（即 `num_buffers == 4`）时，`b_bufs` 额外多分配 1 个槽位（共 `num_buffers + 1 = 5` 个），不再单独分配 `c_smem`，并静态断言 `BLOCK_M == BLOCK_K`（借 1 块 $B$）或 `BLOCK_M == 2 * BLOCK_K`（借 2 块 $B$）。
2. **剥离首块序言（Peeled Inner Loop Prologue）**：进入持久化外层循环前，先为 `idx = 0` 的分块预发射 `num_buffers - 1` 次 TMA 加载（`ki = 0 .. BLOCK_K * (num_buffers - 3)` 再加 `k = BLOCK_K * (num_buffers - 2)`）。
3. **首拍 MMA 与延迟等待 TMA 写回**：在每次外层循环开头，先发射新分块的第 1 拍 `issue_mma_stealb`，若启用 `STEALB`，随即在首次覆写 `b_bufs` 的 TMA 加载之前执行 `tma.store_wait(pendings=0, deps=[b_bufs])`，从而将上一分块的 TMA 写回与下一分块的首拍 MMA 重叠执行。
4. **排空循环与下一分块序言融合（Fused Drain + Next Prologue）**：在主循环结束后，递增 `idx` 并计算下一个分块的坐标 `(off_m, off_n)`，通过谓词 `pred = idx < num_tiles` 保护下一分块的预取加载（避免条件分支控制流开销），将其直接融合进当前分块最后 `num_buffers - 2` 次 MMA 排空循环中，随后再发射第 `num_buffers - 1` 次预取加载。
5. **三种收尾写回路径**：
   - `not STEALB`：等待专用 `c_smem` 上一轮写回完成，存入新结果，`fence_async_shared()` 后发射异步 TMA 存储；
   - `STEALB and BLOCK_M == BLOCK_K`：直接借用 `b_bufs[producer % (num_buffers + STEALB)]` 执行单次 TMA 存储；
   - `STEALB and BLOCK_M == 2 * BLOCK_K`：在 `take_result(splitn=True)` 下按 `32x32b_splitn` 加载结果，将 `c` 沿 $N$ 维切分为左右两半 `c0, c1`，分别借用 `b_bufs[producer % 5]` 与 `b_bufs[(producer + 1) % 5]` 并通过 `.reinterpret(...)` 重新解释为 `[BLOCK_M, BLOCK_N // 2]` 的 `c_half_desc` 布局，最后连续发射两次异步 TMA 存储。
6. **全局收尾排空**：外层循环结束后执行最终的 `tma.store_wait(pendings=0, deps=[b_bufs if STEALB else c_smem])`，确保最后一个分块的 TMA 存储全部落盘后内核才退出。

---

## 全维度 $K$ 扫频基准测试与 cuBLAS 对比

最后，我们在固定 $M = N = 8192$、扫频 $K \in \{512, 1024, 2048, 4096, 8192, 16384\}$ 的矩阵规模下，对比四种实现的端到端吞吐量：非持久化流水线内核（`nonpersistent`）、基础持久化内核（`persistent`）、跨分块流水线持久化内核（`pipelined`）以及官方 `cuBLASLt`（`cublas`）。

```python
if __name__ == "__main__":
    args = {
        "BLOCK_M": 128,
        "BLOCK_N": 256,
        "BLOCK_K": 64,
        "num_buffers": 3 if is_hopper else 4,
        "num_warps": 8 if is_hopper else 4,
    }
    scheduler = PersistentTileScheduler if is_hopper else GroupedPersistentTileScheduler(8)
    nonpersistent = partial(matmul_pipelined, **args)
    persistent = partial(persistent_matmul, **args, SchedulerImpl=scheduler)
    persistent_pipelined = partial(persistent_matmul_pipelined, **args, SchedulerImpl=scheduler)

    M, N = 8192, 8192
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    print("Benchmarking pipelined persistent")
    print("=================================")
    print("    K     nonpersistent    persistent   pipelined    cublas")
    for K in [2**i for i in range(9, 15)]:
        as_flops = partial(get_flops, M=M, N=N, K=K)
        A = torch.randn(M, K, device="cuda", dtype=torch.float16)
        B = torch.randn(K, N, device="cuda", dtype=torch.float16)
        BT = B.T.contiguous()
        r0 = as_flops(triton.testing.do_bench_cudagraph(lambda: nonpersistent(A, B, C)))
        r1 = as_flops(triton.testing.do_bench_cudagraph(lambda: persistent(A, B, C)))
        r2 = as_flops(triton.testing.do_bench_cudagraph(lambda: persistent_pipelined(A, B, C)))
        r3 = as_flops(triton.testing.do_bench(lambda: cublas.matmul(A, BT, C)))
        print(f"{K:>5} {r0:>17.2f} {r1:>13.2f} {r2:>11.2f} {r3:>9.2f}")
```

### Blackwell 实测吞吐量对比（TFLOPS/s）

| $K$ | `nonpersistent` | `persistent` | `pipelined` | `cublas` |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 615.86 | 828.70 | **993.50** | 1108.11 |
| 1024 | 997.16 | 1077.28 | **1173.31** | 1347.44 |
| 2048 | 1152.74 | **1190.55** | 1133.37 | 1435.01 |
| 4096 | 1164.05 | 1120.92 | 1143.47 | 1563.98 |
| 8192 | 1160.93 | 1074.97 | **1185.40** | 1491.84 |
| 16384 | 1185.62 | 1096.34 | **1296.93** | 1548.42 |

### Hopper 实测吞吐量对比（TFLOPS/s）

| $K$ | `nonpersistent` | `persistent` | `pipelined` | `cublas` |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 491.74 | 485.01 | **539.88** | 588.15 |
| 1024 | 554.24 | 575.02 | **602.52** | 588.32 |
| 2048 | 573.87 | 594.72 | **625.91** | 615.58 |
| 4096 | 609.36 | 630.10 | **640.48** | 646.30 |
| 8192 | 629.44 | 646.22 | **661.57** | 661.11 |
| 16384 | 653.79 | 660.29 | **670.00** | 665.49 |

---

## 架构性能洞察与核心总结

正如预期，经过跨分块流水线化后的持久化矩阵乘法在较小 $K$ 维度下相对非持久化版本获得了更大幅度的性能加速。当 SM 总数不能整除输出分块总数时，负载均衡尤为棘手：在 $8192 \times 8192$ 矩阵规模下，Hopper 与 Blackwell 的每 SM 平均分块数分别落在约 **13.5 块**与 **15.5 块**的中间位置（处于严重的尾波不均区间）。

在 **Hopper** 上，我们的流水线持久化内核已足以与 cuBLAS 抗衡，甚至在中等及大 $K$ 维度下实现了反超；不过在极小 $K$（如 $K=512$）时，cuBLAS 仍具有明确优势。而在 **Blackwell** 上，两者差距依然明显，cuBLAS 显著更快。

### 关于矩阵乘法性能的关键洞察

- **Hopper 上的软件流水线充分性**：在 Hopper 架构上，对中等和大 $K$ 维度而言，单纯依靠软件流水线就足以逼近硬件峰值性能。
- **cuBLAS 的 2-CTA 矩阵乘法（Distributed Shared Memory）**：cuBLAS 采用了 2-CTA 协作矩阵乘法，利用分布式共享内存（DSMEM）解锁 $256 \times 256$ 的超大指令形状。目前 Gluon 对 2-CTA 的支持尚不完善，但这一特性让 cuBLAS 能够更高效地向 MMA 单元喂入数据——在 Blackwell 上由于 MMA 吞吐量相对 TMA 吞吐量大幅跃升，该优势显得尤为关键。
- **Warp 专业化（Warp Specialization）**：cuBLAS 矩阵乘法采用了 Warp 专业化设计，在 Hopper 上这是小 $K$ 场景下实现收尾阶段（Epilogue）完全重叠的必要条件。
- **Blackwell 上的 TMEM 累加器未双缓冲**：本教程的 Blackwell 实现受限于为同时兼容 Hopper 与 Blackwell 而设计的统一 MMA API——我们**没有对累加器进行双缓冲（Double-Buffering）**，导致 Tensor Memory（TMEM）中多达 **256 列处于闲置状态**。
- **Blackwell 动态持久化调度（`clusterlaunchcontrol`）**：在 Blackwell 架构上，可以借助 `clusterlaunchcontrol`（CLC）硬件特性，让持久化内核与 GPU 硬件调度器协同执行动态任务分发，兼得持久化重叠与动态负载均衡之长（将在第 12 讲教程中深入探讨）。

### 核心要点回顾（Main Takeaways）

- **持久化内核以静态调度替代 GPU 硬件分块调度**：它允许在相邻工作分块之间实施更深度的片上资源复用与计算/访存重叠，代价是牺牲了硬件级的动态负载均衡能力。
- **跨规模收益特征**：持久化内核往往在较小问题规模（尤其是较小的 $K$ 维度）下收益最显著，但在大问题规模下同样能够提供可观的性能增益。
