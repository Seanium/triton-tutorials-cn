本教程介绍 NVIDIA Blackwell（`SM100+`）架构引入的硬件级动态任务调度机制——**簇启动控制（Cluster Launch Control，CLC）**。借助 CLC，提前完成当前分块计算的线程块（CTA / Cluster）可以异步取消硬件启动队列中尚未启动的簇并接管其工作，从而在不改动矩阵乘计算主循环的前提下显著改善多 SM 间的负载均衡。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/12-cluster-launch-control.py`，完整保留全部 302 行可运行 Python/Gluon 代码，并对所有文档字符串、内联注释、CLC 原语语义以及 GB200 实测基准结果进行逐段中文精译与结构化整理。

---

## 簇启动控制（CLC）概述与核心洞察

**簇启动控制（Cluster Launch Control，CLC）**是 NVIDIA Blackwell（`SM100+`）架构提供的一项硬件特性，用于在线程块（Thread Block / CTA）之间实现硬件辅助的动态工作分发。当某个线程块提前完成自身任务时，它可以取消一个**尚未启动（not-yet-launched）**的簇（Cluster）并接管该簇原本要执行的工作，从而提升多 SM 之间的负载均衡度。

本教程将依次演示以下三项内容：

1. **CLC 核心编程接口（CLC API）**：`try_cancel`、`is_canceled`、`get_first_ctaid`（在 Gluon 中封装为 `program_id(dim)`）。
2. **CLC 异步延迟隐藏**：如何将 CLC 请求与矩阵乘法计算重叠执行，以彻底隐藏硬件调度交互的延迟。
3. **与静态调度持久矩阵乘的性能对比**：在同一套持久化矩阵乘法内核框架下，对比静态调度器与 CLC 动态调度器的实测算力表现。

### 核心洞察（Key Insight）

使用 CLC 最关键的性能优化在于：**在当前分块的 TMA 前导阶段（Prologue）提前发射 CLC 取消请求，并在当前分块计算彻底完成后再检查 CLC 返回结果**。这种“前导发射、尾声验收”的调度编排能够将 CLC 请求往返的硬件延迟完全隐藏在耗时的矩阵乘法计算背后。

### Gluon CLC API 速览

| Gluon API | 语义与功能说明 |
| :--- | :--- |
| `clc.try_cancel(result, mbar)` | 向硬件发起一次异步 CLC 请求，尝试取消调度队列中一个尚未启动的待执行簇，结果写入共享内存缓冲区 `result`，完成后通知 `mbar` |
| `clc_result = clc.load_result(result)` | 将硬件写入共享内存 `result` 的 CLC 响应句柄加载到寄存器中 |
| `clc_result.is_canceled()` | 若成功取消了一个待启动簇则返回 `True`（表示当前块成功窃取到新任务），否则返回 `False` |
| `clc_result.program_id(dim)` | 提取被取消簇在第 `dim` 维上的程序 ID（对应底层 PTX 的 `get_first_ctaid` 查询指令） |

---

## 环境依赖、Blackwell 架构检查与模块复用

首先导入所需的 PyTorch、Triton、Gluon 与 Blackwell 专用硬件原语模块（包括 `TensorDescriptor`、`tma`、`mbarrier`、`fence_async_shared` 以及 `clc`），检查当前 GPU 是否为 Blackwell（计算能力主版本号 $\ge 10$），并复用第 7 节（`07-persistence`）中已经构建好的持久内核辅助组件（如 `MMAv5`、`issue_loads`、`issue_mma` 和 `get_flops`）：

```python
import torch
import triton
import pytest
import importlib

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import tma, mbarrier, fence_async_shared, clc


def is_blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


if __name__ == "__main__" and not is_blackwell():
    raise RuntimeError("This tutorial requires Blackwell (SM100+) GPU")

# Re-use helpers from tutorial 7.
t7 = importlib.import_module("07-persistence")
```

---

## 动态 CLC 调度器与静态调度器对比实现

本教程构建的 CLC 矩阵乘法内核会先处理分配给自己的分块（Tile），然后尝试窃取（steal）额外的未启动分块。CLC 请求在每个分块的前导阶段发出，以便在当前分块计算完毕时结果已经就绪。

整个主内核与第 7 节中的 `persistent_matmul_kernel` 完全一致，唯一区别是将分块调度器抽象为统一的 `SchedulerImpl` 接口（包含 `initialize`、`try_cancel`、`advance` 三个方法），从而可以无缝切换动态 CLC 调度与静态调度。

### 1. CLC 动态分块调度器（`ClcTileScheduler`）

`ClcTileScheduler` 使用 `@gluon.aggregate` 聚合类维护动态调度所需的全部状态：

- `has_work`：布尔张量标量，指示当前 CTA 是否仍有待处理的分块；初始值为 `True`（因为网格按总分块数启动，每个实际被启动的 CTA 必然对应一个合法的初始 `program_id(0)`）。
- `tile_id`：当前正在处理的线性分块编号，初始化为 `gl.program_id(0)`。
- `clc_result_buf`：位于共享内存（SMEM）中的 16 字节响应缓冲区，类型为 `gl.int64`、形状为 `[2]`，使用无交错（Unswizzled）的线性共享布局 `gl.SwizzledSharedLayout(1, 1, 1, [0])`。
- `barrier`：用于同步异步 CLC 硬件写回的 `mbarrier` 描述符，初始化到达计数 `count=1`。
- `phase`：`mbarrier` 的奇偶相位位（初始为 `0`，每次 `advance()` 后通过 `self.phase ^ 1` 翻转）。

```python
@gluon.aggregate
class ClcTileScheduler:
    has_work: gl.tensor
    tile_id: gl.tensor
    clc_result_buf: gl.shared_memory_descriptor
    barrier: gl.shared_memory_descriptor
    phase: gl.tensor

    @gluon.jit
    def initialize(M, N, BLOCK_M, BLOCK_N):
        has_work = gl.to_tensor(True)
        starting_tile_id = gl.program_id(0)

        barrier = mbarrier.allocate_mbarrier()
        clc_result_buffer = gl.allocate_shared_memory(gl.int64, [2], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        mbarrier.init(barrier, count=1)
        phase = gl.to_tensor(0)
        return ClcTileScheduler(has_work, starting_tile_id, clc_result_buffer, barrier, phase)

    @gluon.jit
    def try_cancel(self) -> None:
        clc.try_cancel(self.clc_result_buf, self.barrier)
        mbarrier.expect(self.barrier, 16)

    @gluon.jit
    def advance(self):
        mbarrier.wait(self.barrier, self.phase)
        clc_res = clc.load_result(self.clc_result_buf)
        has_work = clc_res.is_canceled()
        next_tile_id = clc_res.program_id(0)
        return ClcTileScheduler(has_work, next_tile_id, self.clc_result_buf, self.barrier, self.phase ^ 1)
```

关键实现细节说明：

- **`try_cancel(self)`**：调用 `clc.try_cancel(self.clc_result_buf, self.barrier)` 异步提交取消请求，并通过 `mbarrier.expect(self.barrier, 16)` 宣告期望硬件完成 **16 字节**（对应 `2 × int64` 的 128 位 CLC 响应）的异步写入事务。
- **`advance(self)`**：在当前分块计算与写回完毕后调用 `mbarrier.wait(self.barrier, self.phase)` 等待 16 字节响应落入 SMEM；随后用 `clc.load_result` 载入寄存器，调用 `is_canceled()` 判断是否成功窃取到新簇，用 `program_id(0)` 取出新分块编号，并将 `phase` 翻转（`self.phase ^ 1`）以供下一轮复用。由于 `@gluon.aggregate` 不可变，方法返回一个包含新状态的 `ClcTileScheduler` 实例。

### 2. 静态分块调度器（`StaticTileScheduler`）

为了直接对比动态调度带来的性能收益，我们同时实现了一个遵循完全相同接口的静态调度器 `StaticTileScheduler`：

- `initialize`：计算总分块数 `num_tiles = gl.cdiv(M, BLOCK_M) * gl.cdiv(N, BLOCK_N)`，以 `gl.program_id(0)` 作为起始分块，并检查 `starting_tile_id < num_tiles`。
- `try_cancel`：空操作（`pass`），静态调度无需异步请求。
- `advance`：以网格大小 `gl.num_programs(0)`（即 GPU 的 SM 数量）为固定步长推进 `next_tile_id = self.tile_id + gl.num_programs(0)`，直到超出 `num_tiles`。

```python
@gluon.aggregate
class StaticTileScheduler:
    has_work: gl.tensor
    tile_id: gl.tensor
    num_tiles: gl.tensor

    @gluon.jit
    def initialize(M, N, BLOCK_M, BLOCK_N):
        starting_tile_id = gl.program_id(0)
        num_tiles = gl.cdiv(M, BLOCK_M) * gl.cdiv(N, BLOCK_N)
        has_work = starting_tile_id < num_tiles
        return StaticTileScheduler(has_work, starting_tile_id, num_tiles)

    @gluon.jit
    def try_cancel(self) -> None:
        pass

    @gluon.jit
    def advance(self):
        next_tile_id = self.tile_id + gl.num_programs(0)
        has_work = next_tile_id < self.num_tiles
        return StaticTileScheduler(has_work, next_tile_id, self.num_tiles)
```

---

## 持久矩阵乘法内核与宿主机启动器

### 1. 分组 L2 映射（`_compute_pid`）与持久主内核（`persistent_matmul_kernel`）

`_compute_pid` 将一维线性 `tile_id` 映射为按 `GROUP_SIZE_M = 8` 分组排列的二维输出分块坐标 `(pid_m, pid_n)`，以提升 L2 缓存重用率。在 `persistent_matmul_kernel` 中：

1. 在持久外层循环之前，初始化 TMA 流水线所需的 `num_buffers` 个 `mbarrier`、生产者/消费者计数器（`producer = 0`、`consumer = 0`）、`MMAImpl`（Blackwell 上的 `MMAv5`）以及 `SchedulerImpl`（`ClcTileScheduler` 或 `StaticTileScheduler`）。
2. 在 `while scheduler.has_work:` 循环体内：
   - 计算当前分块的 `(pid_m, pid_n)` 与全局偏移 `(off_m, off_n)`；
   - **立即调用 `scheduler.try_cancel()`**，在 TMA 预取与 K 维主循环开始前异步发射下一个分块的窃取请求；
   - 分配 `a_bufs`、`b_bufs` 共享内存环形缓冲区，执行 `num_buffers - 2` 步 TMA 预取前导、主循环的 TMA 与 MMA 流水重叠，以及末尾 `num_buffers - 2` 步 MMA 排空；
   - 等待所有在途 MMA 完成（`mma.wait_num_outstanding(0)`），从 Tensor Memory 取出累加结果 `c`，转为 `dtype` 写入 `c_smem`，执行 `fence_async_shared()` 后通过 `tma.async_store` 写回全局内存并等待写回完成（`tma.store_wait`）；
   - 最后调用 `scheduler = scheduler.advance()` 验收前导阶段发出的 CLC 请求（或静态步进），决定下一轮迭代的 `tile_id` 与退出条件。

```python
@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@gluon.jit
def persistent_matmul_kernel(a_desc, b_desc, c_desc, MMAImpl: gl.constexpr, SchedulerImpl: gl.constexpr,
                             num_buffers: gl.constexpr, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]
    N = c_desc.shape[0]
    M = c_desc.shape[1]

    num_pid_n = gl.cdiv(N, BLOCK_N)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    GROUP_SIZE_M: gl.constexpr = 8
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    # Producer and consumer indices.
    producer = 0
    consumer = 0

    mma = MMAImpl.initialize(dtype, BLOCK_M, BLOCK_N, num_warps)
    scheduler = SchedulerImpl.initialize(M, N, BLOCK_M, BLOCK_N)
    while scheduler.has_work:
        pid_m, pid_n = _compute_pid(scheduler.tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N

        scheduler.try_cancel()

        a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
        b_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
        for k in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
            producer = t7.issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)

        for k in range(BLOCK_K * (num_buffers - 2), K, BLOCK_K):
            producer = t7.issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)
            consumer, mma = t7.issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

        for _ in gl.static_range(num_buffers - 2):
            consumer, mma = t7.issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

        mma = mma.wait_num_outstanding(0)
        c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
        c, mma = mma.take_result()
        c_smem.store(c.to(dtype))
        fence_async_shared()
        tma.async_store(c_desc, [off_m, off_n], c_smem)
        tma.store_wait(pendings=0, deps=[c_smem])
        scheduler = scheduler.advance()
```

### 2. 宿主机启动器（`run_matmul_kernel`）与网格配置差异

注意 `run_matmul_kernel` 中 `use_clc=True` 与 `use_clc=False` 之间**最关键的网格启动（Grid Launch）差异**：

- **启用 CLC（`use_clc=True`）**：启动**完整的逻辑分块网格** `grid = num_pid_m * num_pid_n`，并传入 `SchedulerImpl = ClcTileScheduler`。硬件调度器先在 SM 上驻留第一波 CTA，其余未启动的 CTA 留在硬件启动队列中供运行中的 CTA 通过 `clc.try_cancel` 动态窃取。
- **静态持久化（`use_clc=False`）**：仅启动与物理 SM 数量相等的网格 `grid = dev_props.multi_processor_count`，并传入 `SchedulerImpl = StaticTileScheduler`，每个常驻 CTA 按步长 `num_sms` 静态遍历分配给自己的分块。

```python
def run_matmul_kernel(A, B, C, BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, num_buffers=3, num_warps=4, use_clc=True):
    M, N = C.shape
    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    if use_clc:
        num_pid_m = triton.cdiv(M, BLOCK_M)
        num_pid_n = triton.cdiv(N, BLOCK_N)
        grid = num_pid_m * num_pid_n
        SchedulerImpl = ClcTileScheduler
    else:
        dev_props = torch.cuda.get_device_properties(A.device)
        grid = dev_props.multi_processor_count
        SchedulerImpl = StaticTileScheduler

    MMAImpl = t7.MMAv5
    persistent_matmul_kernel[(grid, )](a_desc, b_desc, c_desc, MMAImpl, SchedulerImpl, num_buffers, num_warps=num_warps)
```

---

## 单元测试与性能基准测试（Benchmark）

### 1. Pytest 正确性测试（`test_op`）

测试覆盖对齐尺寸 $(8192, 8192, 8192)$ 与非对齐边界尺寸 $(1000, 1000, 1000)$，并分别验证 `use_clc=True` 与 `use_clc=False` 两种调度器输出与 `torch.mm` 参考解的一致性：

```python
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("M, N, K", [(8192, 8192, 8192), (1000, 1000, 1000)])
@pytest.mark.parametrize("use_clc", [True, False])
def test_op(M, N, K, use_clc):
    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    C = torch.empty(M, N, device='cuda', dtype=torch.float16)

    C_ref = torch.mm(A, B)
    run_matmul_kernel(A, B, C, use_clc=use_clc)

    torch.testing.assert_close(C, C_ref)
```

### 2. CUDA Graph 基准测试（`benchmark`）

基准脚本使用 `triton.testing.do_bench_cudagraph` 在 $8192 \times 8192 \times 8192$ 的 FP16 矩阵乘法上分别测量静态基线与 CLC 动态调度的有效 TFLOPS，并在结束后执行 $1024 \times 1024$ 的正确性复核：

```python
def benchmark():
    print("=" * 60)
    print("Cluster Launch Control (CLC) Matmul - Blackwell")
    print("=" * 60)

    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name}, SMs: {props.multi_processor_count}")

    M, N, K = 8192, 8192, 8192
    print(f"Matrix: {M}x{N}x{K}")

    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    C = torch.empty(M, N, device='cuda', dtype=torch.float16)

    # Static baseline
    def static_fn():
        run_matmul_kernel(A, B, C, use_clc=False)

    ms = triton.testing.do_bench_cudagraph(static_fn)
    static_tflops = t7.get_flops(ms, M, N, K)
    print(f"\nStatic:     {static_tflops:7.2f} TFLOPS")

    # CLC matmul
    def clc_fn():
        run_matmul_kernel(A, B, C)

    ms = triton.testing.do_bench_cudagraph(clc_fn)
    clc_tflops = t7.get_flops(ms, M, N, K)
    print(f"CLC:        {clc_tflops:7.2f} TFLOPS ({100*clc_tflops/static_tflops:.1f}% of static)")

    # Correctness check
    print("\nVerifying correctness...")
    A_test = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
    B_test = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
    C_ref = torch.mm(A_test, B_test)
    C_clc = torch.empty_like(C_ref)
    run_matmul_kernel(A_test, B_test, C_clc)
    torch.cuda.synchronize()
    max_diff = (C_ref - C_clc).abs().max().item()
    print(f"Max diff: {max_diff:.6f}")
    assert max_diff < 1.0, "Correctness check failed"
    print("✓ Correctness verified")
```

### 3. GB200 实测输出与性能归因分析

在配备 152 个 SM 的 NVIDIA GB200 上，一次典型的基准运行输出如下：

```text
============================================================
Cluster Launch Control (CLC) Matmul - Blackwell
============================================================
Device: NVIDIA GB200, SMs: 152
Matrix: 8192x8192x8192

Static:     1040.13 TFLOPS
CLC:        1080.74 TFLOPS (103.9% of static)
```

官方基准结果揭示了以下三点重要结论：

1. **零计算改动实现 3.9% 加速**：在完全没有修改矩阵乘法计算主循环的情况下，CLC 带来了约 **3.9%** 的加速（不同运行之间会有小幅波动）。其根源在于，即便对于规则的稠密矩阵乘，**不同分块的实际计算耗时始终存在微小的运行时波动**——例如，某些分块的输入数据恰好命中 L2 缓存，而另一些分块则会遭遇缓存未命中（Cache Miss）。在静态调度器下，整个内核的执行时间受制于**最慢的那个 SM** 完成其固定分配的 $\text{num\_tiles} / \text{num\_sms}$ 个分块的总耗时；而 CLC 能够动态平衡负载，让提前完工的 SM 接管更多分块，让耗时较长的 SM 少做分块，从而压缩长尾。
2. **高度不均衡负载下的收益更加显著**：在运行时工作量方差更大的内核中，CLC 的优势会成倍放大——例如**不规则矩阵乘法（Ragged Matmul）**，其中不同输出分块对应的规约维度 $K$ 长度各不相同。
3. **与 Blackwell 之前架构上软件原子计数器的对比**：在 Blackwell 之前的 GPU 架构上，开发者可以通过全局内存中的原子计数器（Global Atomic Counter）追踪下一个可用 `tile_id` 来模拟类似效果；但这种方式需要额外的运行时开销（例如在每次内核启动前必须将全局原子计数器清零），对于本身负载较为均衡的工作负载，这部分清零与原子争用开销往往会抵消掉动态调度带来的收益。

---

## 完整官方源码（`12-cluster-launch-control.py`）

以下为官方上游文件 `upstream/tutorials/gluon/12-cluster-launch-control.py` 的 100% 完整无删减源码，可直接保存并在 Blackwell（`SM100+`）GPU 环境中运行：

```python
"""
Cluster Launch Control (CLC)
============================

Cluster Launch Control (CLC) is a Blackwell (SM100+) hardware feature that enables
dynamic work distribution between thread blocks. When a block finishes early, it can
cancel a not-yet-launched cluster and take over its work, improving load balancing.

This tutorial demonstrates:
1. The CLC API: try_cancel, is_canceled, get_first_ctaid
2. How to overlap CLC with computation to hide latency
3. A comparison with a statically scheduled persistent matmul

Key Insight
-----------
The critical optimization is issuing CLC during the TMA prologue and checking
the result after tile completion. This hides CLC latency behind computation.

CLC API
-------
- ``clc.try_cancel(result, mbar)``: Issue async CLC request to cancel a pending cluster
- ``clc_result = clc.load_result(result)``: Load CLC response into registers
- ``clc_result.is_canceled()``: Returns True if a cluster was successfully canceled
- ``clc_result.program_id(dim)``: Get the canceled cluster's program ID
"""

import torch
import triton
import pytest
import importlib

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import tma, mbarrier, fence_async_shared, clc


def is_blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


if __name__ == "__main__" and not is_blackwell():
    raise RuntimeError("This tutorial requires Blackwell (SM100+) GPU")

# Re-use helpers from tutorial 7.
t7 = importlib.import_module("07-persistence")

# %%
# CLC Matmul Kernel
# -----------------
# This kernel processes its assigned tile, then attempts to steal additional work.
# CLC is issued during the prologue so the result is ready after tile completion.
#
# This is identical to the persistent_matmul_kernel from tutorial 7, except for the
# changed ClcTileScheduler interface to support dynamic scheduling.


@gluon.aggregate
class ClcTileScheduler:
    has_work: gl.tensor
    tile_id: gl.tensor
    clc_result_buf: gl.shared_memory_descriptor
    barrier: gl.shared_memory_descriptor
    phase: gl.tensor

    @gluon.jit
    def initialize(M, N, BLOCK_M, BLOCK_N):
        has_work = gl.to_tensor(True)
        starting_tile_id = gl.program_id(0)

        barrier = mbarrier.allocate_mbarrier()
        clc_result_buffer = gl.allocate_shared_memory(gl.int64, [2], gl.SwizzledSharedLayout(1, 1, 1, [0]))
        mbarrier.init(barrier, count=1)
        phase = gl.to_tensor(0)
        return ClcTileScheduler(has_work, starting_tile_id, clc_result_buffer, barrier, phase)

    @gluon.jit
    def try_cancel(self) -> None:
        clc.try_cancel(self.clc_result_buf, self.barrier)
        mbarrier.expect(self.barrier, 16)

    @gluon.jit
    def advance(self):
        mbarrier.wait(self.barrier, self.phase)
        clc_res = clc.load_result(self.clc_result_buf)
        has_work = clc_res.is_canceled()
        next_tile_id = clc_res.program_id(0)
        return ClcTileScheduler(has_work, next_tile_id, self.clc_result_buf, self.barrier, self.phase ^ 1)


# %%
# We also implement a static scheduler that conforms to the same interface,
# so we can directly compare the benifits of dynamic scheduling.


@gluon.aggregate
class StaticTileScheduler:
    has_work: gl.tensor
    tile_id: gl.tensor
    num_tiles: gl.tensor

    @gluon.jit
    def initialize(M, N, BLOCK_M, BLOCK_N):
        starting_tile_id = gl.program_id(0)
        num_tiles = gl.cdiv(M, BLOCK_M) * gl.cdiv(N, BLOCK_N)
        has_work = starting_tile_id < num_tiles
        return StaticTileScheduler(has_work, starting_tile_id, num_tiles)

    @gluon.jit
    def try_cancel(self) -> None:
        pass

    @gluon.jit
    def advance(self):
        next_tile_id = self.tile_id + gl.num_programs(0)
        has_work = next_tile_id < self.num_tiles
        return StaticTileScheduler(has_work, next_tile_id, self.num_tiles)


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@gluon.jit
def persistent_matmul_kernel(a_desc, b_desc, c_desc, MMAImpl: gl.constexpr, SchedulerImpl: gl.constexpr,
                             num_buffers: gl.constexpr, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]
    N = c_desc.shape[0]
    M = c_desc.shape[1]

    num_pid_n = gl.cdiv(N, BLOCK_N)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    GROUP_SIZE_M: gl.constexpr = 8
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)
    # Producer and consumer indices.
    producer = 0
    consumer = 0

    mma = MMAImpl.initialize(dtype, BLOCK_M, BLOCK_N, num_warps)
    scheduler = SchedulerImpl.initialize(M, N, BLOCK_M, BLOCK_N)
    while scheduler.has_work:
        pid_m, pid_n = _compute_pid(scheduler.tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        off_m = pid_m * BLOCK_M
        off_n = pid_n * BLOCK_N

        scheduler.try_cancel()

        a_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + a_desc.block_type.shape, a_desc.layout)
        b_bufs = gl.allocate_shared_memory(dtype, [num_buffers] + b_desc.block_type.shape, b_desc.layout)
        for k in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
            producer = t7.issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)

        for k in range(BLOCK_K * (num_buffers - 2), K, BLOCK_K):
            producer = t7.issue_loads(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, num_buffers)
            consumer, mma = t7.issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

        for _ in gl.static_range(num_buffers - 2):
            consumer, mma = t7.issue_mma(consumer, mma, bars, a_bufs, b_bufs, num_buffers)

        mma = mma.wait_num_outstanding(0)
        c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
        c, mma = mma.take_result()
        c_smem.store(c.to(dtype))
        fence_async_shared()
        tma.async_store(c_desc, [off_m, off_n], c_smem)
        tma.store_wait(pendings=0, deps=[c_smem])
        scheduler = scheduler.advance()


def run_matmul_kernel(A, B, C, BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, num_buffers=3, num_warps=4, use_clc=True):
    M, N = C.shape
    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    if use_clc:
        num_pid_m = triton.cdiv(M, BLOCK_M)
        num_pid_n = triton.cdiv(N, BLOCK_N)
        grid = num_pid_m * num_pid_n
        SchedulerImpl = ClcTileScheduler
    else:
        dev_props = torch.cuda.get_device_properties(A.device)
        grid = dev_props.multi_processor_count
        SchedulerImpl = StaticTileScheduler

    MMAImpl = t7.MMAv5
    persistent_matmul_kernel[(grid, )](a_desc, b_desc, c_desc, MMAImpl, SchedulerImpl, num_buffers, num_warps=num_warps)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("M, N, K", [(8192, 8192, 8192), (1000, 1000, 1000)])
@pytest.mark.parametrize("use_clc", [True, False])
def test_op(M, N, K, use_clc):
    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    C = torch.empty(M, N, device='cuda', dtype=torch.float16)

    C_ref = torch.mm(A, B)
    run_matmul_kernel(A, B, C, use_clc=use_clc)

    torch.testing.assert_close(C, C_ref)


# %%
# Benchmark
# ---------


def benchmark():
    print("=" * 60)
    print("Cluster Launch Control (CLC) Matmul - Blackwell")
    print("=" * 60)

    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name}, SMs: {props.multi_processor_count}")

    M, N, K = 8192, 8192, 8192
    print(f"Matrix: {M}x{N}x{K}")

    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    C = torch.empty(M, N, device='cuda', dtype=torch.float16)

    # Static baseline
    def static_fn():
        run_matmul_kernel(A, B, C, use_clc=False)

    ms = triton.testing.do_bench_cudagraph(static_fn)
    static_tflops = t7.get_flops(ms, M, N, K)
    print(f"\nStatic:     {static_tflops:7.2f} TFLOPS")

    # CLC matmul
    def clc_fn():
        run_matmul_kernel(A, B, C)

    ms = triton.testing.do_bench_cudagraph(clc_fn)
    clc_tflops = t7.get_flops(ms, M, N, K)
    print(f"CLC:        {clc_tflops:7.2f} TFLOPS ({100*clc_tflops/static_tflops:.1f}% of static)")

    # Correctness check
    print("\nVerifying correctness...")
    A_test = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
    B_test = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
    C_ref = torch.mm(A_test, B_test)
    C_clc = torch.empty_like(C_ref)
    run_matmul_kernel(A_test, B_test, C_clc)
    torch.cuda.synchronize()
    max_diff = (C_ref - C_clc).abs().max().item()
    print(f"Max diff: {max_diff:.6f}")
    assert max_diff < 1.0, "Correctness check failed"
    print("✓ Correctness verified")


# %%
# A sample run of this benchmark may look like,
#
# ============================================================
# Cluster Launch Control (CLC) Matmul - Blackwell
# ============================================================
# Device: NVIDIA GB200, SMs: 152
# Matrix: 8192x8192x8192
#
# Static:     1040.13 TFLOPS
# CLC:        1080.74 TFLOPS (103.9% of static)
#
# Notice that we've achieved a 3.9% speedup (which will vary run to run),
# without improving the actual matmul computation at all. This is because there
# is always a slight variance between the time taken to compute each tile. For
# example, one may have inputs already cached in L2 and another might suffer a
# cache miss. With a static scheduler, the kernel takes as long as it takes the
# slowest SM to complete it's assigned `num_tiles / num_sms` tiles. However, CLC
# allows us to better balance the load by give more work to the SMs that finish
# early and less to those that are taking longer.
#
# This effect will be even more pronounced in kernels that have more run-time
# variation, e.g. in a ragged matmul where the k dim is different for different
# output tiles.
#
# Note that a similar effect can be achieved on pre-blackwell by using a global
# atomic counter to track the next available tile id. However, this requires
# additional run time overhead to zero out the counter before launching the
# kernel which may nullify the benefit for reasonably-balanced workloads.

if __name__ == "__main__":
    benchmark()
```
