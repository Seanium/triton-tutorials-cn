本教程系统讲解 **Multi-CTA（多 CTA 协同 / Thread Block Cluster / CGA）** 编程模型及其在 NVIDIA Hopper 与 Blackwell GPU 上的 Gluon 实现，涵盖多 CTA 线性布局（`cga_layout`）、跨 CTA 自动归约的 Multi-CTA Softmax、跨 CTA `mbarrier` 同步语义、Blackwell 专属的 **2-CTA 协同矩阵乘（2CTA `tcgen05_mma`）**、**TMA 多播（TMA Multicast）**、将 TMA 多播与 `tcgen05_mma` 结合的 K 维循环流水线，以及最终对标并局部超越 cuBLAS 的**光速级（Speed of Light）持久化多 CTA Warp-Specialized + CLC GEMM 内核**。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/14-multicta.py`，完整保留全部可运行 Python/Gluon 源码（覆盖第 66–1169 行全部定义、测试与基准脚本），并对全部文档字符串、正文说明、内联注释与实测基准数据进行逐段中文精译与结构化整理。

---

## Multi-CTA 与 CGA 编程模型概述

从 Hopper 架构开始，NVIDIA 在 GPU 线程层级结构中引入了一个全新的线程组层级——**CGA（Cooperative Grid Array，在 CUDA 中常称为 Thread Block Cluster）**。一个 CGA 是由最多 **16 个 CTA** 组成的协同群体，这些 CTA 可以在硬件层面直接相互协作：

- **协作式 HBM 加载**：通过 **TMA 多播（TMA Broadcasting / Multicast）** 从 HBM 协同加载同一份数据并广播至多个 CTA 的共享内存；
- **片上数据交换**：通过直接访问彼此的共享内存来交换数据，通常称为**分布式共享内存（Distributed Shared Memory，DSMEM）**；
- **Blackwell 2-CTA 协同矩阵乘**：自 Blackwell 架构起，成对的 CTA（CTA Pair）可以协同计算单个矩阵乘法指令的结果；
- **选择性集群同步**：可以通过 `mbarrier` 对 CGA 集群中的任意子集进行选择性同步。

当然，不同的 CTA 可能会、也可能不会被调度到同一个 SM 上执行（事实上，官方文档并不对此提供任何保证）。因此，跨 CTA 的同步或访问其他 CTA 的共享内存，其代价**远远高于**单个 CTA 内部的共享内存访问或线程同步。由此可见，使用 CGA 编程的核心原则在于：**尽可能最大化 CTA 之间的计算与访存协作，同时绝不引入任何不必要的跨 CTA 同步点。**

---

## Multi-CTA 布局（Multi-CTA Layouts）

在 Gluon 中，张量布局可以非常自然地在多个 CTA 之间进行切分（Sharding）。例如，在一个包含 4 个 Warp 和 2 个 CTA 的程序中，我们可以声明如下的 `BlockedLayout`：

```python
gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0], cga_layout=[[1, 0]])
```

这里的 `cga_layout` 表示 `[[1, 0]]` 是一个线性布局（Linear Layout）。在此例中，它表示这两个 CTA 沿着张量的第 0 维将整个张量切分为两个连续的子张量（Contiguous Subtensors）。

类似地，如果我们有 8 个 CTA，希望先用前 4 个 CTA 沿第 0 维切分一个共享内存描述符，再用后 4 个 CTA（更准确地说是其余维度的切分基）沿第 1 维进行切分，其布局可以写成：

```python
gl.NVMMASharedLayout.get_default_for([M, N], gl.float16, cga_layout=[[1, 0], [2, 0], [0, 1]])
```

`cga_layout` 始终包含 $\log_2(\text{numCTAs})$ 个基向量（Bases），并且它总是表示将完整张量切分为**连续的数据块（Contiguous Chunks）**。对于那些 CTA 并非将张量切分为连续子张量的更一般切分模式，例如如下的 CTA 与 Warp 交错排列：

| 切分块分布 |
| :--- |
| `CTA0 warp0` |
| `CTA1 warp0` |
| `CTA0 warp1` |
| `CTA1 warp1` |

开发者可以使用寄存器侧的 `LinearEncoding` 以及共享内存侧的 `SharedLinearEncoding`。在这些通用线性布局中，不再存在单独名为 `CGALayout` 的属性，而是将 CGA 切分直接作为 `LinearLayout` 的一部分编码在名为 `block` 的输入维度下。上述交错布局因此可以写作：

```python
gl.LinearEncoding(warps=[[2]], block=[[1]])
```

因为此时我们是先沿着 CTA（`block` 维度，步长 1）切分，然后再沿着 Warp（`warps` 维度，步长 2）切分。

---

## 基础导入、设备检测与辅助函数

首先导入 Gluon 核心语言模块、Blackwell 原语（`TensorMemoryLayout`、`allocate_tensor_memory`、`clc`、`tcgen05_commit`、`tcgen05_mma`、`tcgen05_mma_barrier_count`、`tensor_memory_descriptor`）、Hopper 原语（`mbarrier`、`tma`、`TensorDescriptor`），并复用第 08 节（`08-warp-specialization`）中的 `Counter` 与 `cublas` 工具。

```python
import importlib
import pytest
import torch
import triton

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    clc,
    tcgen05_commit,
    tcgen05_mma,
    tcgen05_mma_barrier_count,
    tensor_memory_descriptor,
)
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# Re-use baseline tutorials for comparisons.
t8 = importlib.import_module("08-warp-specialization")


def is_hopper_or_newer():
    if not torch.cuda.is_available():
        return False
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] >= 9


def is_blackwell():
    if not torch.cuda.is_available():
        return False
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] == 10


if __name__ == "__main__" and not is_blackwell():
    raise RuntimeError("This tutorial requires a Blackwell NVIDIA GPU")


def tflops(ms, M, N, K):
    return 2 * M * N * K * 1e-12 / (ms * 1e-3)


def gbps(ms, num_bytes):
    return num_bytes * 1e-9 / (ms * 1e-3)


def pick_multicta_softmax_config(n_cols):
    warp_thresholds = [(3072, 1), (6144, 2)]
    cluster_thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]

    num_warps = next((v for limit, v in warp_thresholds if n_cols <= limit), 4)
    cluster_n = next((v for limit, v in cluster_thresholds if n_cols <= limit), 16)
    return {
        "num_warps": num_warps,
        "num_ctas": cluster_n,
    }
```

---

## 示例一：基于跨 CTA 自动归约的 Multi-CTA Softmax

启动 Multi-CTA 内核只需传入 `num_ctas > 1`，其中 `num_ctas` 必须是 2 的幂且满足 `num_ctas <= 16`。

当源布局与目标布局对 CTA 维度的切分方式不同时，布局驱动型操作（Layout-driven Operations，例如 `gl.convert_layout`、`gl.reduce` 和 `gl.sum`）会**自动利用集群（Cluster）机制完成跨 CTA 通信与归约**。

下面的内核将输入矩阵的同一行切分到多个 CTA 上，直接利用 `gl.max` 与 `gl.sum` 内置的跨 CTA 自动归约能力，一次性完成数值稳定的按行 Softmax 计算。如果没有 CGA，一旦行宽超出单个 CTA 的寄存器容量，我们就不得不退回到多轮迭代归约（Iterative Reduction）或多内核拆分（Multi-Kernel）的实现方案。

```python
@gluon.jit
def multicta_softmax_kernel(
    x_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    BLOCK_N: gl.constexpr,
):
    pid = gl.program_id(0)
    cga_layout: gl.constexpr = ((1, ), (2, ), (4, ), (8, ), (16, ))[:gl.num_ctas().bit_length() - 1]
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [gl.num_warps()], [0], cga_layout=cga_layout)
    offs_n = gl.arange(0, BLOCK_N, layout)
    mask = offs_n < BLOCK_N
    row_start = pid * x_row_stride
    out_row_start = pid * out_row_stride
    x = gl.load(x_ptr + row_start + offs_n, mask=mask, other=-float("inf"))
    row_max = gl.max(x, axis=0)
    y = gl.exp(x - row_max)
    row_sum = gl.sum(y, axis=0)
    z = y * (1.0 / row_sum)
    gl.store(out_ptr + out_row_start + offs_n, z, mask=mask)


def multicta_softmax_f32(x, out=None):
    M, N = x.shape
    cfg = pick_multicta_softmax_config(N)
    if out is None:
        out = torch.empty_like(x)

    multicta_softmax_kernel[(M, )](
        x,
        out,
        x.stride(0),
        out.stride(0),
        BLOCK_N=N,
        num_warps=cfg["num_warps"],
        num_ctas=cfg["num_ctas"],
    )
    return out


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
@pytest.mark.parametrize("M, N", [(64, 64), (64, 256), (16, 2**16)])
def test_multicta_softmax_f32(M, N):
    x = torch.randn((M, N), device="cuda", dtype=torch.float32)
    out = multicta_softmax_f32(x)
    ref = torch.softmax(x, dim=1)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def benchmark_multicta_softmax_f32():
    SOFTMAX_BENCH_SHAPES = [
        (2**15, 2**8),
        (2**15, 2**9),
        (2**15, 2**10),
        (2**15, 2**11),
        (2**15, 2**12),
        (2**15, 2**13),
        (2**15, 2**14),
        (2**15, 2**15),
        (2**15, 2**16),
        (2**14, 2**17),
        (2**13, 2**18),
    ]
    print("Benchmarking multicta_softmax")
    print("============================")
    print("  shape         CTAs  warps  time (ms)  bandwidth (GB/s)")
    for M, N in SOFTMAX_BENCH_SHAPES:
        cfg = pick_multicta_softmax_config(N)
        x = torch.empty((M, N), device="cuda", dtype=torch.float32).uniform_(-1, 1)
        out = torch.empty_like(x)
        ms = triton.testing.do_bench_cudagraph(lambda: multicta_softmax_f32(x, out))
        num_bytes = 2 * x.numel() * x.element_size()
        print(f"{M:>6} x {N:<6}  {cfg['num_ctas']:>4}  {cfg['num_warps']:>5}  {ms:>9.3f}  {gbps(ms, num_bytes):>16.2f}")


if __name__ == "__main__" and is_hopper_or_newer():
    benchmark_multicta_softmax_f32()
```

### Softmax 实测基准结果

```text
Benchmarking multicta_softmax
============================
  shape         CTAs  warps  time (ms)  bandwidth (GB/s)
 32768 x 256        1      1      0.018           3661.46
 32768 x 512        1      1      0.020           6746.45
 32768 x 1024       1      1      0.040           6740.50
 32768 x 2048       1      1      0.078           6920.01
 32768 x 4096       1      2      0.152           7065.25
 32768 x 8192       1      4      0.301           7136.76
 32768 x 16384      1      4      0.600           7157.74
 32768 x 32768      2      4      1.312           6545.11
 32768 x 65536      4      4      2.836           6057.26
 16384 x 131072     8      4      3.142           5468.66
  8192 x 262144    16      4      3.627           4736.15
```

可以看到，借助 Multi-CTA 跨块自动归约，即便行宽扩展到 $262{,}144$（256K 列），我们依然能够在全尺寸范围内取得非常出色的显存带宽利用率。

---

## Multi-CTA 同步机制（Multi-CTA Synchronization）

由于集群中的不同 CTA 可能分布在不同的 SM 上，跨 CTA 同步的延迟远高于 CTA 内部同步。因此，Gluon 只提供较为保守的**自动同步保证**，其余异步操作的同步必须由开发者显式管理：

- **自动同步范围**：当源布局与目标布局对 CTA 维度的切分不同时，Gluon 会在 `gl.convert_layout`、`gl.reduce` 和 `gl.sum` 等操作之间自动插入同步原语；
- **手动同步范围**：其余所有异步硬件指令——如 TMA、WGMMA、`TCGen5MMA` 等——都必须由内核编写者通过 `mbarrier` 显式同步，其核心范式与单 CTA 内核相同。

### `MBarrierLayout` 的 `cga_layout` 语义

对于多 CTA `mbarrier`，其 `cga_layout` 的语义与张量切分略有不同。正如第 02 节（`02-layouts.py`）所述，一个线性布局表示从二元域向量空间 $\mathbb{F}_2^n$ 到 $\mathbb{F}_2^m$ 的线性映射。对于 `mbarrier` 而言，`cga_layout` 表示从 `numCTAs`（2 的幂）到**所代表的屏障数量**的映射。

例如，我们可以定义一个每个 CTA 都拥有独立屏障的 `mbarrier` 布局（源注释以 $3 \times 3$ 单位矩阵的二进制列向量为例）：

```python
num_ctas: gl.constexpr = 4
bar = gl.allocate_shared_memory(gl.int64, [num_ctas], MBarrierLayout(cga_layout=[[1], [2], [4]]))
```

也就是说，我们通过列向量（二进制形式）定义 `cga_layout` 矩阵，它代表了一个 $3 \times 3$ 的单位矩阵。由于这种“每 CTA 独立屏障”的模式极其常见，Gluon 提供了便捷的辅助函数来直接创建它：

```python
bar = mbarrier.allocate_mbarrier()
```

进一步地，屏障布局也支持**跨 CTA 共享同步**。例如，在一个 8-CTA 内核中，我们可以按如下方式定义一个 **2-CTA 共享 `mbarrier`**：

```python
bar = gl.allocate_shared_memory(gl.int64, [4], MBarrierLayout(cga_layout=[[0], [1], [2]]))
```

请注意，此时非零基向量只有 `[1]` 和 `[2]`，因此总共只有 $2^2 = 4$ 个物理屏障，尽管在 8-CTA 内核中共有 $\log_2(8) = 3$ 个输入基（对应 $2^3 = 8$ 个 CTA）。该布局在第 0 列上进行了**广播（Broadcasting，基为 `[0]`）**，这意味着任意仅在第 0 个比特位上不同的两个 CTA 将共享同一个屏障：例如 `CTA0` 与 `CTA1` 共享一个屏障，`CTA2` 与 `CTA3` 共享一个屏障，依此类推。

组内编号最小的 CTA 被称为**主导 CTA（Lead CTA）**。在上述布局中，所有偶数编号的 CTA 都是各自配对组的 Lead CTA。

一般地，一个 `mbarrier` 的 `cga_layout` 是由序列 `[[2**i] for i in range(k)]`（其中 $k \le \log_2(\text{num\_ctas})$）与 $\log_2(\text{num\_ctas}) - k$ 个零基向量 `[0]` 交错排列构成的。

### 多 CTA `mbarrier` 操作的统一推广语义

所有作用于屏障的操作都可以自然地推广到多 CTA 屏障上，具体语义如下：

- **`mbarrier.init`**：将传入的 `count` 参数自动乘以该组内的 CTA 数量，并且**仅在 Lead CTA 上执行初始化**；
- **`mbarrier.expect`**：将传入的 `size_per_cta` 参数自动乘以该组内的 CTA 数量，并且**仅在 Lead CTA 上设置字节期望**；由于一次 `expect` 同时也计作一次到达（Arrival），所有非 Lead CTA 也会向 Lead CTA 发出一次到达信号；
- **`mbarrier.arrive`**：组内的每一个 CTA 都会向 Lead CTA 的屏障发出到达信号；
- **`mbarrier.wait`**：**只有 Lead CTA** 在该屏障上阻塞等待。

### 跨 CTA 初始化顺序与 `warp_specialize` 规则

跨 CTA 使用的屏障必须遵守一条额外的内存序规则：**所有相关的 `mbarrier.init` 必须在任何 CTA 使用该屏障之前全部完成**。这条规则不仅适用于本身就是跨 CTA 的屏障，也适用于将被多播（Multicast）或 2CTA 操作消费的每 CTA 独立屏障（Per-CTA Barriers）。编译器会自动通过一个强集群屏障（Strong Cluster Barrier），或者一条 `fence.mbarrier_init.release.cluster` 配合松弛集群屏障（Relaxed Cluster Barrier），来保证初始化与使用之间的严格顺序。

在 `gl.warp_specialize` 内部，集群屏障同步的是**跨 CTA 的同一个对应分区（Corresponding Partition）**。因此，当多个 CTA 协同推进时，每个分区自身都必须能够独立取得进展（避免跨分区死锁）。编译器有时会在操作之间自动插入集群屏障，例如当布局转换需要复用共享内存存储时。

---

## Blackwell 2-CTA 协同 `TCGen5MMA`

在 **2CTA 模式**下，`tcgen05_mma` 指令使用成对 CTA（即 `CTA0` 与 `CTA1`、`CTA2` 与 `CTA3`，依此类推）中的数据来协同计算矩阵乘法结果。

从数学上看，它计算的是两个操作数的**外积式分块（Outer Product）**：
- 左操作数（LHS，`A`）沿 $M$ 维切分到成对 CTA 上，其 `cga_layout` 的第一个基向量为 `(1, 0)`；
- 右操作数（RHS，`B`）沿 $N$ 维切分到成对 CTA 上，其 `cga_layout` 的第一个基向量为 `(0, 1)`；
- 累加器与输出（`Acc / C`）同样沿 $M$ 维切分，其 `cga_layout` 的第一个基向量为 `(1, 0)`。

与单 CTA 模式相同，`TensorMemoryLayout` 的 `blockM` 形状即对应底层指令的 $M$ 维度，可取 `64` 或 `128`。

上述外积布局规定了必需的数据排布方式：LHS 为 `(1, 0)`，RHS 为 `(0, 1)`，累加器/输出为 `(1, 0)`。在此基础上，启用 2CTA 模式需要 **2 项必需的代码改动**，以及在等待 MMA 完成时的 **第 3 项改动**：

1. 在累加器布局上启用 2CTA 模式：`TensorMemoryLayout(..., two_ctas=True)`；
2. 对于任何必须在 Lead CTA 发射 `tcgen05_mma` 之前等待就绪的屏障，创建时必须传入 `two_ctas=True`：`mbarrier.allocate_mbarrier(..., two_ctas=True)`；
3. 当初始化用于等待 MMA 完成的 `mbarrier` 时，向 `tcgen05_mma_barrier_count` 传入 `two_ctas=...`。

之所以 MMA 前置屏障需要 `two_ctas=True`，是因为 Lead CTA 在发射 2-CTA 集合矩阵乘指令之前，必须等待配对中**两行（两个 CTA）**的数据均已就绪。在下面的单 Tile 示例中，该前置屏障是 `tma_bar`；而在后文的流水线矩阵乘内核中，对应的则是 `load_ready_bars` 与 `acc_empty_bars`（这也与 `03-matmul-multicta.py` 中的 2CTA 改动点完全一致）。

相对地，**`mma_bar` 本身不需要 `two_ctas=True`**：因为 `tcgen05_mma` 会自动将其完成信号多播（Multicast）给配对中的两个 CTA。此外需要牢记一条硬件级约束：**一旦一个内核中有一条 `tcgen05_mma` 使用了 2CTA 模式，该内核中的所有 `tcgen05_mma` 指令都必须使用 2CTA 模式。**

下面的 `two_cta_tcgen05_kernel` 展示了单个 Tile 上的 2CTA `TCGen5MMA` 基本模式。请注意，当 TMA 需要反向等待 `tcgen05_mma`（即进入 K 维循环或引入 TMA 多播）时，该模式还会略有变化，我们将在下一节展开说明。

```python
@gluon.jit
def two_cta_tcgen05_kernel(a_desc, b_desc, c_desc):
    gl.static_assert(gl.num_ctas() == 2)

    cluster_m: gl.constexpr = a_desc.block_shape[0]
    tile_n: gl.constexpr = b_desc.block_shape[1]
    cta_m: gl.constexpr = cluster_m // 2
    cga_layout: gl.constexpr = c_desc.layout.cga_layout

    smem_a = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_shape, a_desc.layout)
    smem_b = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_shape, b_desc.layout)

    tma_bar = mbarrier.allocate_mbarrier(two_ctas=True)
    mma_bar = mbarrier.allocate_mbarrier()
    mbarrier.init(tma_bar, count=1)
    mbarrier.init(mma_bar, count=1)

    mbarrier.expect(tma_bar, a_desc.nbytes_per_cta + b_desc.nbytes_per_cta)
    tma.async_load(a_desc, [0, 0], tma_bar, smem_a)
    tma.async_load(b_desc, [0, 0], tma_bar, smem_b)
    mbarrier.wait(tma_bar, phase=0, deps=[smem_a, smem_b])
    mbarrier.invalidate(tma_bar)

    acc_layout: gl.constexpr = TensorMemoryLayout(
        block=(cta_m, tile_n),
        col_stride=1,
        cga_layout=cga_layout,
        two_ctas=True,
    )
    acc = allocate_tensor_memory(gl.float32, [cluster_m, tile_n], acc_layout)

    tcgen05_mma(smem_a, smem_b, acc, use_acc=False, mbarriers=[mma_bar])
    mbarrier.wait(mma_bar, phase=0, deps=[smem_a, smem_b])
    mbarrier.invalidate(mma_bar)

    c_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_shape, c_desc.layout)
    c_smem.store(acc.load().to(c_desc.dtype))
    tma.async_store(c_desc, [0, 0], c_smem)


def run_two_cta_tcgen05(a, b, c):
    M, N, K = a.shape[0], b.shape[1], a.shape[1]
    a_layout = gl.NVMMASharedLayout.get_default_for([M, K], gl.float16, cga_layout=[(1, 0)])
    b_layout = gl.NVMMASharedLayout.get_default_for([K, N], gl.float16, cga_layout=[(0, 1)])
    c_layout = gl.NVMMASharedLayout.get_default_for([M, N], gl.float16, cga_layout=[(1, 0)])

    a_desc = TensorDescriptor.from_tensor(a, [M, K], a_layout)
    b_desc = TensorDescriptor.from_tensor(b, [K, N], b_layout)
    c_desc = TensorDescriptor.from_tensor(c, [M, N], c_layout)

    two_cta_tcgen05_kernel[(1, )](a_desc, b_desc, c_desc, num_warps=4, num_ctas=2)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_two_cta_tcgen05():
    M, N, K = 256, 128, 64
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    c = torch.empty((M, N), device="cuda", dtype=torch.float16)

    run_two_cta_tcgen05(a, b, c)
    torch.testing.assert_close(c, torch.matmul(a, b), atol=1e-1, rtol=1e-2)
```

相对于单 CTA 版本，上面的代码仅做了三处直观的改动：调整了操作数布局、在累加器布局上设置 `two_ctas=True`，以及在 TMA 交接屏障上设置 `two_ctas=True`。需要特别注意的是，**`mbarrier.expect` 传入的字节数仍然是单个 CTA 的字节数（`nbytes_per_cta`）**，而不是整个 CTA 对的总字节数（`mbarrier.expect` 会在底层自动乘以组内 CTA 数）。

当这一模式被放进 `for` 循环中并且/或者叠加 TMA 多播时，还需要一些额外的同步调整，下面我们立即展开。

---

## TMA 多播（TMA with Multicast）

自 Hopper 架构起，TMA 引擎支持将同一份全局显存数据**多播（Multicast）**到集群中的多个 CTA。这一特性在两种场景下尤为关键：
- 在 Hopper 架构的多 CTA 内核中（因为 `wgmma` 不具备 2CTA 协同模式）；
- 在 Blackwell 及后续架构中，当使用的集群规模超过 2 个 CTA（`num_ctas > 2`）时。

给定累加器/输出矩阵的 `cga_layout`，我们可以按照如下通用规则推导出操作数 `A` 和 `B` 对应的 `cga_layout`：

```python
# Example cga_layout
cga_layout = [(1, 0), (2, 0), (0, 1)]


def get_cga_layout(layout, op_idx, two_ctas):
    assert op_idx in (0, 1)
    if not layout:
        return layout

    # Broadcast along K (the reduction dimension)
    # We multiply by 2 for op_idx == 1, as we have added the (0, 1) basis.
    def broadcast(b):
        mul = 2 if two_ctas else 1
        return (b[0], 0) if op_idx == 0 else (0, mul * b[1])

    if not two_ctas:
        return tuple(map(broadcast, layout))

    # 2CTA performs an outer product so bases are [1, 0] and [0, 1]
    assert layout[0] == (1, 0)
    first = (1, 0) if op_idx == 0 else (0, 1)
    return (first, *map(broadcast, layout[1:]))


cga_layout_a = get_cga_layout(cga_layout, 0, two_ctas=False)
cga_layout_b = get_cga_layout(cga_layout, 1, two_ctas=False)
```

换言之，在非 2CTA 模式下，`A` 和 `B` 的 `cga_layout` 就是将 `C` 的 `cga_layout` 中各自对应的归约内维（$K$ 维）置零得到的结果；而在 2CTA 模式下，由于第一个基向量执行外积切分（`A` 为 `(1, 0)`，`B` 为 `(0, 1)`），剩余基向量同样沿 $K$ 维广播，且对 `B`（`op_idx == 1`）的非零 $N$ 维基乘以 `2`（以跳过已被首基 `(0, 1)` 占据的低位切分）。

这意味着 `A` 和/或 `B` 的某些基向量会变为零向量 `(0, 0)`，从而表示不同的 CTA 需要加载同一份数据。此时启用 TMA 多播可以让这些 CTA 只需发起一次全局/L2 访问，即可高效地命中 L2 缓存并将数据同时分发到各目标 CTA 的共享内存。

上述广播布局定义了哪些 CTA 应当接收相同的 Tile。在此基础上，一个完整的流水线矩阵乘内核包含**三处 `multicast=True` 配置点**：

1. `tma.async_load(..., multicast=True)`：将加载的 Tile 多播发送给广播组内的每一个 CTA；
2. `tcgen05_mma(..., multicast=True)`：在下一轮 TMA 覆写共享内存 Tile 之前，将其 `mbarrier` 到达信号多播给广播组内的所有相关 CTA；
3. `tcgen05_mma_barrier_count(..., multicast=True, ...)`：使用与多播组规模匹配的到达计数来初始化该 `mbarrier`。

除此之外，TMA 多播本身的同步流程与普通加载完全一致：初始化屏障、用 `expect` 登记预期字节数、发射 TMA、随后在屏障上 `wait`。之所以无需修改等待侧的 API，是因为 TMA 硬件指令会自动将其到达信号原子地广播给多播组中的每一个 CTA。

TMA 的目标共享内存必须使用广播型 `cga_layout`，以确保组内两个 CTA 接收到同一份共享内存 Tile。除非内核处于 2CTA 模式，否则 TMA 屏障仍保持为普通的每 CTA 一维屏障。

下面的最小示例演示了单个 Tile 的 TMA 多播拷贝：先将数据多播加载到两个 CTA 的共享内存中，再将其写回全局显存。

```python
@gluon.jit
def tma_multicast_copy_kernel(in_desc, out_desc):
    gl.static_assert(gl.num_ctas() == 2)

    smem = gl.allocate_shared_memory(in_desc.dtype, in_desc.block_shape, in_desc.layout)
    # This kernel is not in 2CTA mode, so the TMA barrier is per-CTA.
    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)

    mbarrier.expect(bar, in_desc.nbytes_per_cta)
    tma.async_load(in_desc, [0, 0], bar, smem, multicast=True)
    mbarrier.wait(bar, phase=0, deps=[smem])

    tma.async_store(out_desc, [0, 0], smem)


def run_tma_multicast_copy(inp, out):
    layout = gl.NVMMASharedLayout.get_default_for(inp.shape, gl.float16, cga_layout=[[0, 0]])
    in_desc = TensorDescriptor.from_tensor(inp, inp.shape, layout)
    out_desc = TensorDescriptor.from_tensor(out, inp.shape, layout)

    tma_multicast_copy_kernel[(1, )](in_desc, out_desc, num_warps=4, num_ctas=2)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_tma_multicast_copy():
    M, N = 128, 128
    inp = torch.randn((M, N), device="cuda", dtype=torch.float16)
    out = torch.empty_like(inp)

    run_tma_multicast_copy(inp, out)
    torch.testing.assert_close(out, inp, atol=0, rtol=0)
```

---

## 循环流水线：将 TMA（多播）接入 `tcgen05_mma`

接下来我们演示将 TMA（启用或不启用多播）与 `tcgen05_mma` 流水线混合使用的**完全通用写法**。

在 $K$ 维循环中，每一轮的 `tcgen05_mma` 必须等到**其多播组内所有 CTA 均已消费完当前共享内存数据**后，才能放行下一轮迭代；否则，下一轮的 TMA 加载会提前覆写上一轮仍在被其他 CTA 消费的共享内存数据。

因此，在此场景下我们需要：
1. 使用 `tcgen05_mma_barrier_count` 计算多播组内需要汇集到 `mma_bar` 的到达计数；
2. 在 `tcgen05_mma` 指令上设置 `multicast=True` 标志，以指示它向整个多播组广播完成到达信号，确保所有共享操作数的 CTA 都完成后才继续下一轮。

由于这些辅助接口都是高度泛化的，这套模板同样无需修改即可无缝兼容非多播内核或非 2CTA 内核。

```python
@gluon.jit
def tma_tcgen05_kernel(a_desc, b_desc, out_desc, NUM_K_TILES: gl.constexpr, acc_tmem_layout: gl.constexpr):
    block_m: gl.constexpr = a_desc.block_shape[0]
    block_k: gl.constexpr = a_desc.block_shape[1]
    block_n: gl.constexpr = b_desc.block_shape[1]

    smem_a = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_shape, a_desc.layout)
    smem_b = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_shape, b_desc.layout)

    acc_tmem = allocate_tensor_memory(gl.float32, [block_m, block_n], acc_tmem_layout)
    tma_bar = mbarrier.allocate_mbarrier(two_ctas=True)
    mma_bar = mbarrier.allocate_mbarrier()
    mbarrier.init(tma_bar, count=1)
    mbarrier.init(
        mma_bar, count=tcgen05_mma_barrier_count([smem_a, smem_b], multicast=True,
                                                 two_ctas=acc_tmem.type.layout.two_ctas))

    phase_tma = 0
    phase_mma = 0

    for k in range(NUM_K_TILES):
        mbarrier.expect(tma_bar, a_desc.nbytes_per_cta + b_desc.nbytes_per_cta)
        tma.async_load(a_desc, [0, k * block_k], tma_bar, smem_a, multicast=True)
        tma.async_load(b_desc, [k * block_k, 0], tma_bar, smem_b, multicast=True)
        mbarrier.wait(tma_bar, phase=phase_tma, deps=[smem_a, smem_b])
        phase_tma ^= 1

        tcgen05_mma(smem_a, smem_b, acc_tmem, use_acc=(k != 0), multicast=True, mbarriers=[mma_bar])
        mbarrier.wait(mma_bar, phase=phase_mma, deps=[smem_a, smem_b])
        phase_mma ^= 1

    mbarrier.invalidate(tma_bar)
    mbarrier.invalidate(mma_bar)

    out_smem = gl.allocate_shared_memory(out_desc.dtype, out_desc.block_shape, out_desc.layout)
    out_smem.store(acc_tmem.load().to(out_desc.dtype))
    tma.async_store(out_desc, [0, 0], out_smem)


def tma_tcgen05_example(a, b):
    BLOCK_M = 512
    BLOCK_N = 128
    BLOCK_K = 64
    NUM_K_TILES = 2
    cga_layout_a = ((1, 0), (2, 0))
    cga_layout_b = ((0, 1), (0, 0))
    cga_layout_c = ((1, 0), (2, 0))

    M, K = a.shape
    Kb, N = b.shape
    if K != Kb:
        raise ValueError(f"inner dimensions must match, got {K} and {Kb}")
    if M != BLOCK_M or N != BLOCK_N or K != BLOCK_K * NUM_K_TILES:
        raise ValueError(f"expected shapes {(BLOCK_M, BLOCK_K * NUM_K_TILES)} x "
                         f"{(BLOCK_K * NUM_K_TILES, BLOCK_N)}, got {tuple(a.shape)} x {tuple(b.shape)}")

    out = torch.empty((M, N), device="cuda", dtype=torch.float16)
    a_layout = gl.NVMMASharedLayout.get_default_for([M, BLOCK_K], gl.float16, cga_layout=cga_layout_a)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, N], gl.float16, cga_layout=cga_layout_b)
    c_layout = gl.NVMMASharedLayout.get_default_for([M, N], gl.float16, cga_layout=cga_layout_c)
    acc_tmem_layout = TensorMemoryLayout(block=(128, N), col_stride=1, cga_layout=cga_layout_c, two_ctas=True)
    a_desc = TensorDescriptor.from_tensor(a, [M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(b, [BLOCK_K, N], b_layout)
    c_desc = TensorDescriptor.from_tensor(out, [M, N], c_layout)

    tma_tcgen05_kernel[(1, )](
        a_desc,
        b_desc,
        c_desc,
        NUM_K_TILES,
        acc_tmem_layout,
        num_warps=4,
        num_ctas=4,
    )
    return out


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_tma_tcgen05():
    M = 512
    N = 128
    K = 128
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)

    out = tma_tcgen05_example(a, b)
    torch.testing.assert_close(out, torch.matmul(a, b), atol=1e-1, rtol=1e-2)
```

---

## 光速级多 CTA 矩阵乘法内核（A Speed Of Light Matmul Kernel）

最后，我们展示一种完全通用的高性能矩阵乘法内核编写方法：它将 TMA（支持可选多播）接入 **Warp-Specialized `tcgen05_mma` 流水线**。

在本示例中，我们将第 12 节（`12-cluster-launch-control.py`）介绍的 **集群启动控制（Cluster Launch Control，CLC）** 动态调度思想推广到 Warp-Specialized 内核中：专门新增了一个独立的 **CLC 调度分区（`matmul_clc_partition`）** 来负责发起 CLC 请求、计算坐标并将其结果广播给集群中的所有 CTA。

此外，我们还引入了一个名为 `_planar_snake` 的辅助函数，通过对线性 `tile_id` 进行平面蛇形（Planar Snake）重排来显著改善输出分块的 **L2 缓存局部性（L2 Locality）**。

### 调度器辅助工具：切分维度、平面蛇形 Swizzle 与 CLC 消费者

```python
Counter = t8.Counter
cublas = t8.cublas


@gluon.constexpr_function
def get_split_dim(cga_layout, dim):
    return 1 << sum(b[dim] != 0 for b in cga_layout)


@gluon.jit
def _planar_snake(lin_idx, m_tiles, n_tiles, minor_dim: gl.constexpr, tile_width: gl.constexpr):
    major_size = n_tiles if minor_dim == 0 else m_tiles
    minor_size = m_tiles if minor_dim == 0 else n_tiles

    full_minor_tiles = minor_size // tile_width
    full_minor_size = full_minor_tiles * tile_width
    full_elements = full_minor_tiles * tile_width * major_size

    minor_tile_idx = lin_idx // (tile_width * major_size)

    full_minor_within = lin_idx % tile_width
    full_major_within = (lin_idx // tile_width) % major_size
    full_minor = minor_tile_idx * tile_width + full_minor_within
    full_major = gl.where((minor_tile_idx % 2) == 0, full_major_within, major_size - 1 - full_major_within)

    partial_width = minor_size - full_minor_size
    partial_width = gl.where(partial_width > 0, partial_width, 1)
    partial_lin = lin_idx - full_elements
    partial_minor_within = partial_lin % partial_width
    partial_major_within = (partial_lin // partial_width) % major_size
    partial_minor = minor_tile_idx * tile_width + partial_minor_within
    partial_major = gl.where((minor_tile_idx % 2) == 0, partial_major_within, major_size - 1 - partial_major_within)

    in_full_tile = lin_idx < full_elements
    minor = gl.where(in_full_tile, full_minor, partial_minor)
    major = gl.where(in_full_tile, full_major, partial_major)

    if minor_dim == 0:
        return minor, major
    return major, minor


@gluon.aggregate
class ClcTileSchedulerConsumer:
    has_work: gl.tensor
    tile_id: gl.tensor
    pid_m: gl.tensor
    pid_n: gl.tensor
    num_pid_m: gl.tensor
    num_pid_n: gl.tensor
    TILE_M: gl.constexpr
    TILE_N: gl.constexpr
    MINOR_DIM: gl.constexpr
    GRID_TILE_WIDTH: gl.constexpr
    clc_result_buffers: gl.shared_memory_descriptor
    clc_barriers: gl.shared_memory_descriptor
    clc_planar_pid_buffers: gl.shared_memory_descriptor
    clc_planar_ready_bars: gl.shared_memory_descriptor
    clc_consumed_bars: gl.shared_memory_descriptor
    counter: Counter
    consumed_counter: Counter

    @gluon.jit
    def initialize(M, N, TILE_M: gl.constexpr, TILE_N: gl.constexpr, MINOR_DIM: gl.constexpr,
                   GRID_TILE_WIDTH: gl.constexpr, clc_result_buffers, clc_barriers, clc_planar_pid_buffers,
                   clc_planar_ready_bars, clc_consumed_bars):
        tile_id = gl.program_id(axis=0)
        num_pid_m = gl.cdiv(M, TILE_M)
        num_pid_n = gl.cdiv(N, TILE_N)
        pid_m, pid_n = _planar_snake(tile_id, num_pid_m, num_pid_n, MINOR_DIM, GRID_TILE_WIDTH)
        return ClcTileSchedulerConsumer(
            gl.to_tensor(True),
            tile_id,
            pid_m,
            pid_n,
            num_pid_m,
            num_pid_n,
            TILE_M,
            TILE_N,
            MINOR_DIM,
            GRID_TILE_WIDTH,
            clc_result_buffers,
            clc_barriers,
            clc_planar_pid_buffers,
            clc_planar_ready_bars,
            clc_consumed_bars,
            Counter.create(0, clc_barriers.shape[0]),
            Counter.create(0, clc_barriers.shape[0]),
        )

    @gluon.jit
    def get_offsets(self):
        return self.pid_m * self.TILE_M, self.pid_n * self.TILE_N

    @gluon.jit
    def step(self, iteration):
        consumed_counter = self.consumed_counter
        if iteration > 0:
            mbarrier.arrive(self.clc_consumed_bars.index(consumed_counter.index))
            consumed_counter = consumed_counter.next()

        counter = self.counter
        barrier = self.clc_barriers.index(counter.index)
        result = self.clc_result_buffers.index(counter.index)
        mbarrier.wait(barrier, counter.phase)
        clc_res = clc.load_result(result)
        mbarrier.wait(self.clc_planar_ready_bars.index(counter.index), counter.phase)
        planar_slot = self.clc_planar_pid_buffers.index(counter.index)
        planar_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0],
                                                       [[0]] * (gl.num_ctas().bit_length() - 1))
        packed_pid = planar_slot.load(planar_layout).reshape([])
        pid_m = ((packed_pid >> 32) & 0xFFFFFFFF).to(gl.int32)
        pid_n = (packed_pid & 0xFFFFFFFF).to(gl.int32)
        has_work = clc_res.is_canceled()
        tile_id = self.tile_id
        if has_work:
            tile_id = clc_res.program_id(0)
        return ClcTileSchedulerConsumer(
            has_work,
            tile_id,
            pid_m,
            pid_n,
            self.num_pid_m,
            self.num_pid_n,
            self.TILE_M,
            self.TILE_N,
            self.MINOR_DIM,
            self.GRID_TILE_WIDTH,
            self.clc_result_buffers,
            self.clc_barriers,
            self.clc_planar_pid_buffers,
            self.clc_planar_ready_bars,
            self.clc_consumed_bars,
            counter.next(),
            consumed_counter,
        )
```

### 四大 Warp-Specialized 分区（CLC / Load / MMA / Epilogue）

我们通过 `@gluon.aggregate` 聚合结构体 `MatmulPartitionArgs` 将描述符、多阶段共享内存缓冲区、Tensor Memory 累加器及全部同步屏障打包传递给四个特化分区：

1. **`matmul_clc_partition`**：负责等待 CLC 槽位被其余 3 个分区消费完毕，发起 `clc.try_cancel`（在 `from_cta=0x0` 上期望 16 字节响应），计算 `_planar_snake` 后的 `(pid_m, pid_n)` 并打包为 `int64` 存入广播布局的共享内存，随后触发 `clc_planar_ready_bars`；
2. **`matmul_load_partition`**：消费 CLC 坐标，在 `STAGES` 级环形缓冲区上通过 `tma.async_load(..., multicast=True)` 异步预取 `A` 与 `B`；
3. **`matmul_mma_partition`**：等待 `acc_empty_bars` 与 `load_ready_bars`（均为 `two_ctas=True`），沿 $K$ 维连续发射 `tcgen05_mma(..., multicast=True, mbarriers=[load_empty_bars])`，并在 $K$ 循环结束时通过 `tcgen05_commit` 提交 `acc_ready_bars`；
4. **`matmul_epilogue_partition`**：等待 `acc_ready_bars` 后，沿 $N$ 维按 `split_tile_n` 切分为 `subtile_factor` 个子块（Subtile），在 `SUBTILE_STAGES` 级小型共享内存环形缓冲区上流水线化地完成 `TMEM -> 寄存器转换 -> SMEM -> TMA Store`，最后触发 `acc_empty_bars` 释放累加器。

```python
@gluon.aggregate
class MatmulPartitionArgs:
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
    clc_result_buffers: gl.shared_memory_descriptor
    clc_barriers: gl.shared_memory_descriptor
    clc_planar_pid_buffers: gl.shared_memory_descriptor
    clc_planar_ready_bars: gl.shared_memory_descriptor
    clc_consumed_bars: gl.shared_memory_descriptor
    MINOR_DIM: gl.constexpr
    GRID_TILE_WIDTH: gl.constexpr
    SUBTILE_STAGES: gl.constexpr

    @gluon.jit
    def get_clc_consumer(self):
        return ClcTileSchedulerConsumer.initialize(
            self.c_desc.shape[0],
            self.c_desc.shape[1],
            self.a_desc.block_shape[0],
            self.b_desc.block_shape[1],
            self.MINOR_DIM,
            self.GRID_TILE_WIDTH,
            self.clc_result_buffers,
            self.clc_barriers,
            self.clc_planar_pid_buffers,
            self.clc_planar_ready_bars,
            self.clc_consumed_bars,
        )


@gluon.jit
def matmul_clc_partition(p):
    tile_m: gl.constexpr = p.a_desc.block_shape[0]
    tile_n: gl.constexpr = p.b_desc.block_shape[1]
    has_work = gl.to_tensor(True)
    num_pid_m = gl.cdiv(p.c_desc.shape[0], tile_m)
    num_pid_n = gl.cdiv(p.c_desc.shape[1], tile_n)
    state = Counter.create(0, p.clc_barriers.shape[0])
    consumed_state = Counter.create(1, p.clc_barriers.shape[0])
    acc_stages: gl.constexpr = p.clc_barriers.shape[0]
    i = 0
    while has_work:
        mbarrier.wait(p.clc_consumed_bars.index(consumed_state.index), consumed_state.phase, pred=(i >= acc_stages))
        barrier = p.clc_barriers.index(state.index)
        result = p.clc_result_buffers.index(state.index)
        mbarrier.expect(barrier, 16, from_cta=0x0)
        clc.try_cancel(result, barrier)
        mbarrier.wait(barrier, state.phase)
        clc_res = clc.load_result(result)
        has_work = clc_res.is_canceled()
        pid_m = gl.to_tensor(0)
        pid_n = gl.to_tensor(0)
        if has_work:
            tile_id = clc_res.program_id(0)
            pid_m, pid_n = _planar_snake(tile_id, num_pid_m, num_pid_n, p.MINOR_DIM, p.GRID_TILE_WIDTH)
        packed_pid = (pid_m.to(gl.int64) << 32) | (pid_n.to(gl.int64) & 0xFFFFFFFF)
        planar_slot = p.clc_planar_pid_buffers.index(state.index)
        planar_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0],
                                                       [[0]] * (gl.num_ctas().bit_length() - 1))
        planar_slot.store(gl.full([1], packed_pid, gl.int64, layout=planar_layout))
        mbarrier.arrive(p.clc_planar_ready_bars.index(state.index))
        state = state.next()
        consumed_state = consumed_state.next()
        i += 1


@gluon.jit
def matmul_load_partition(p):
    block_k: gl.constexpr = p.a_desc.block_shape[1]
    K = p.a_desc.shape[1]

    concurrent_loads: gl.constexpr = p.load_ready_bars.shape[0]
    state = Counter.create(1, concurrent_loads)
    scheduler = p.get_clc_consumer()

    i = 0
    while scheduler.has_work:
        off_m, off_n = scheduler.get_offsets()
        for k in range(0, K, block_k):
            pred = (i > 0) or (k >= block_k * concurrent_loads)
            mbarrier.wait(p.load_empty_bars.index(state.index), state.phase, pred=pred)
            bar = p.load_ready_bars.index(state.index)
            mbarrier.expect(bar, p.a_desc.nbytes_per_cta + p.b_desc.nbytes_per_cta)
            tma.async_load(p.a_desc, [off_m, k], bar, p.a_bufs.index(state.index), multicast=True)
            tma.async_load(p.b_desc, [k, off_n], bar, p.b_bufs.index(state.index), multicast=True)
            state = state.next()
        scheduler = scheduler.step(i)
        i += 1


@gluon.jit
def matmul_mma_partition(p):
    block_k: gl.constexpr = p.a_desc.block_shape[1]
    K = p.a_desc.shape[1]
    acc_stages: gl.constexpr = p.acc_empty_bars.shape[0]

    load_state = Counter.create(0, p.load_empty_bars.shape[0])
    acc_state = Counter.create(1, acc_stages)
    scheduler = p.get_clc_consumer()

    i = 0
    while scheduler.has_work:
        acc_buf = p.acc_bufs.index(acc_state.index)
        mbarrier.wait(p.acc_empty_bars.index(acc_state.index), acc_state.phase, pred=(i >= acc_stages))
        use_acc = False
        for k in range(0, K, block_k):
            mbarrier.wait(p.load_ready_bars.index(load_state.index), load_state.phase)
            tcgen05_mma(
                p.a_bufs.index(load_state.index),
                p.b_bufs.index(load_state.index),
                acc_buf,
                use_acc=use_acc,
                multicast=True,
                mbarriers=[p.load_empty_bars.index(load_state.index)],
            )
            load_state = load_state.next()
            use_acc = True
        tcgen05_commit(p.acc_ready_bars.index(acc_state.index), descs=[p.a_bufs.index(0), p.b_bufs.index(0)])
        acc_state = acc_state.next()
        scheduler = scheduler.step(i)
        i += 1


@gluon.jit
def matmul_epilogue_partition(p):
    tile_m: gl.constexpr = p.a_desc.block_shape[0]
    tile_n: gl.constexpr = p.b_desc.block_shape[1]
    split_tile_n: gl.constexpr = p.c_desc.block_shape[1]
    # Separate knobs: SUBTILE_STAGES controls shared-memory usage,
    # and SUBTILE_FACTOR is the maximum number of subtiles into which we can split the tile.
    subtile_factor: gl.constexpr = tile_n // split_tile_n
    subtile_stages: gl.constexpr = p.SUBTILE_STAGES
    acc_stages: gl.constexpr = p.acc_empty_bars.shape[0]
    dtype: gl.constexpr = p.c_desc.dtype

    acc_state = Counter.create(0, acc_stages)
    acc_smems = gl.allocate_shared_memory(dtype, [subtile_stages, tile_m, split_tile_n], p.c_desc.layout)
    sub_acc_state = Counter.create(0, subtile_stages)
    scheduler = p.get_clc_consumer()

    i = 0
    while scheduler.has_work:
        off_m, off_n = scheduler.get_offsets()
        mbarrier.wait(p.acc_ready_bars.index(acc_state.index), acc_state.phase)
        acc_buf = p.acc_bufs.index(acc_state.index)

        for s in gl.static_range(subtile_factor):
            acc_sub = acc_buf.slice(split_tile_n * s, split_tile_n)
            acc_smem = acc_smems.index(sub_acc_state.index)
            acc = acc_sub.load().to(dtype)
            tma.store_wait(pendings=subtile_stages - 1, deps=[acc_smem])
            acc_smem.store(acc)
            tma.async_store(p.c_desc, [off_m, off_n + split_tile_n * s], acc_smem)
            sub_acc_state = sub_acc_state.next()
        mbarrier.arrive(p.acc_empty_bars.index(acc_state.index))
        acc_state = acc_state.next()
        scheduler = scheduler.step(i)
        i += 1
```

### 入口内核、宿主机启动器、单元测试与 cuBLAS 对比基准

入口内核 `matmul_multicta_kernel` 会在调用 `gl.warp_specialize` 之前分配并初始化所有屏障。其中部分屏障是跨 CTA 屏障，另有部分原本属于每 CTA 的屏障会被多播或 2CTA 操作所消费；编译器会在任何分区使用这些屏障之前，自动在跨 CTA 层面同步所有初始化操作。

```python
# The entry kernel allocates and initializes every barrier before
# `gl.warp_specialize`. Some of these barriers are cross-CTA barriers, and some
# otherwise per-CTA barriers are consumed by multicast or 2CTA operations. The
# compiler synchronizes these initializations across CTAs before any partition
# can use the barriers.
@gluon.jit
def matmul_multicta_kernel(
    a_desc,
    b_desc,
    c_desc,
    M,
    N,
    K,
    BLOCK_SIZE_M: gl.constexpr,
    BLOCK_SIZE_N: gl.constexpr,
    BLOCK_SIZE_K: gl.constexpr,
    GRID_MINOR_DIM: gl.constexpr,
    GRID_TILE_WIDTH: gl.constexpr,
    STAGES: gl.constexpr,
    ACC_STAGES: gl.constexpr,
    CGA_LAYOUT: gl.constexpr,
    EPILOGUE_SIZE_N: gl.constexpr,
    SUBTILE_STAGES: gl.constexpr,
):
    block_m: gl.constexpr = a_desc.block_shape[0]
    block_n: gl.constexpr = b_desc.block_shape[1]
    two_ctas: gl.constexpr = gl.num_ctas() > 1
    n_partitions: gl.constexpr = 4

    dtype: gl.constexpr = a_desc.dtype
    a_bufs = gl.allocate_shared_memory(dtype, [STAGES] + a_desc.block_shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(dtype, [STAGES] + b_desc.block_shape, b_desc.layout)
    tmem_layout: gl.constexpr = TensorMemoryLayout(
        [BLOCK_SIZE_M, block_n // get_split_dim(CGA_LAYOUT, 1)],
        col_stride=1,
        cga_layout=CGA_LAYOUT,
        two_ctas=two_ctas,
    )
    acc_bufs = allocate_tensor_memory(gl.float32, [ACC_STAGES, block_m, block_n], tmem_layout)
    mma_barrier_count: gl.constexpr = tcgen05_mma_barrier_count([a_bufs.index(0), b_bufs.index(0)], multicast=True,
                                                                two_ctas=acc_bufs.index(0).type.layout.two_ctas)

    load_empty_bars = mbarrier.allocate_mbarrier(batch=STAGES)
    load_ready_bars = mbarrier.allocate_mbarrier(batch=STAGES, two_ctas=two_ctas)
    for i in gl.static_range(STAGES):
        mbarrier.init(load_empty_bars.index(i), count=mma_barrier_count)
        mbarrier.init(load_ready_bars.index(i), count=1)

    acc_empty_bars = mbarrier.allocate_mbarrier(batch=ACC_STAGES, two_ctas=two_ctas)
    acc_ready_bars = mbarrier.allocate_mbarrier(batch=ACC_STAGES)
    for i in gl.static_range(ACC_STAGES):
        mbarrier.init(acc_empty_bars.index(i), count=1)
        mbarrier.init(acc_ready_bars.index(i), count=mma_barrier_count)

    clc_barriers = mbarrier.allocate_mbarrier(batch=ACC_STAGES)
    clc_planar_ready_bars = mbarrier.allocate_mbarrier(batch=ACC_STAGES)
    cga_layout: gl.constexpr = [[0]] * (gl.num_ctas().bit_length() - 1)
    clc_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0], cga_layout=cga_layout)
    clc_consumed_bars = gl.allocate_shared_memory(gl.int64, [ACC_STAGES, 1], clc_layout)
    for i in gl.static_range(ACC_STAGES):
        mbarrier.init(clc_barriers.index(i), count=1)
        mbarrier.init(clc_planar_ready_bars.index(i), count=1)
        mbarrier.init(clc_consumed_bars.index(i), count=n_partitions - 1)

    clc_result_buffers = gl.allocate_shared_memory(
        gl.int64,
        [clc_barriers.shape[0], 2],
        clc_layout,
    )
    clc_planar_pid_buffers = gl.allocate_shared_memory(gl.int64, [clc_barriers.shape[0], 1], clc_layout)

    p = MatmulPartitionArgs(
        a_desc,
        b_desc,
        c_desc,
        a_bufs,
        b_bufs,
        load_empty_bars,
        load_ready_bars,
        acc_bufs,
        acc_empty_bars,
        acc_ready_bars,
        clc_result_buffers,
        clc_barriers,
        clc_planar_pid_buffers,
        clc_planar_ready_bars,
        clc_consumed_bars,
        GRID_MINOR_DIM,
        GRID_TILE_WIDTH,
        SUBTILE_STAGES,
    )

    gl.warp_specialize([
        (matmul_epilogue_partition, (p, )),
        (matmul_load_partition, (p, )),
        (matmul_mma_partition, (p, )),
        (matmul_clc_partition, (p, )),
    ], [1, 1, 1], [24, 24, 24])


def matmul_multicta(
        a,
        b,
        out=None,
        *,
        block_size_m=128,
        block_size_n=256,
        block_size_k=64,
        grid_minor_dim=0,
        grid_tile_width=16,
        stages=6,
        acc_stages=2,
        cga_layout=((1, 0), ),
        epilogue_size_n=32,
        subtile_stages=4,
):
    if block_size_n // get_split_dim(cga_layout, 1) > 256:
        raise ValueError(
            f"cga_layout={list(cga_layout)} only supports BLOCK_SIZE_N <= {256 * get_split_dim(cga_layout, 1)}")

    M, K = a.shape
    K1, N = b.shape
    if K != K1:
        raise ValueError(f"incompatible shapes: {a.shape} and {b.shape}")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("matmul only supports fp16 inputs")

    if out is None:
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    else:
        if out.shape != (M, N):
            raise ValueError(f"Output has invalid shape {out.shape}, expected {(M, N)}")
        c = out

    tile_m = block_size_m * get_split_dim(cga_layout, 0)
    two_ctas = bool(cga_layout)
    a_layout = gl.NVMMASharedLayout.get_default_for([tile_m, block_size_k], gl.float16,
                                                    cga_layout=get_cga_layout(cga_layout, 0, two_ctas))
    b_layout = gl.NVMMASharedLayout.get_default_for([block_size_k, block_size_n], gl.float16,
                                                    cga_layout=get_cga_layout(cga_layout, 1, two_ctas))
    c_layout = gl.NVMMASharedLayout.get_default_for([tile_m, epilogue_size_n], gl.float16, cga_layout=cga_layout)

    a_desc = TensorDescriptor.from_tensor(a, [tile_m, block_size_k], a_layout)
    b_desc = TensorDescriptor.from_tensor(b, [block_size_k, block_size_n], b_layout)
    c_desc = TensorDescriptor.from_tensor(c, [tile_m, epilogue_size_n], c_layout)

    def grid(meta):
        tile_m = meta["BLOCK_SIZE_M"] * get_split_dim(meta["CGA_LAYOUT"], 0)
        tile_n = meta["BLOCK_SIZE_N"]
        num_tiles = triton.cdiv(M, tile_m) * triton.cdiv(N, tile_n)
        return (num_tiles, )

    matmul_multicta_kernel[grid](
        a_desc,
        b_desc,
        c_desc,
        M,
        N,
        K,
        block_size_m,
        block_size_n,
        block_size_k,
        grid_minor_dim,
        grid_tile_width,
        stages,
        acc_stages,
        cga_layout,
        epilogue_size_n,
        subtile_stages,
        num_warps=4,
        num_ctas=2**len(cga_layout),
    )
    return c


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_matmul_multicta():
    M, N, K = 1024, 1024, 512
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    c = matmul_multicta(a, b)
    torch.testing.assert_close(c, torch.matmul(a, b), atol=1e-1, rtol=1e-2)


if __name__ == "__main__" and is_blackwell():
    print("Benchmarking matmul_multicta")
    print("============================")
    cfg = {
        "block_size_m": 128,
        "block_size_n": 256,
        "block_size_k": 64,
        "grid_minor_dim": 0,
        "grid_tile_width": 16,
        "stages": 6,
        "acc_stages": 2,
        "cga_layout": ((1, 0), ),
        "epilogue_size_n": 32,
        "subtile_stages": 4,
    }

    M, N = 8192, 8192
    C = torch.empty((M, N), device="cuda", dtype=torch.float16)
    print("    K         multi-CTA    cublas")
    for K in [2**i for i in range(9, 15)]:
        A = torch.randn((M, K), device="cuda", dtype=torch.float16)
        B = torch.randn((K, N), device="cuda", dtype=torch.float16)
        BT = B.T.contiguous()
        r0 = tflops(triton.testing.do_bench(lambda: matmul_multicta(A, B, out=C, **cfg), warmup=200, rep=1000), M, N, K)
        r1 = tflops(triton.testing.do_bench(lambda: cublas.matmul(A, BT, C), warmup=200, rep=1000), M, N, K)
        print(f"{K:>5} {r0:>17.2f} {r1:>9.2f}")
```

### Blackwell 实测性能基准（对比 cuBLAS，单位：TFLOPS）

在 $M = 8192, N = 8192$、FP16 输入配置下（2-CTA 协同、`256 × 256 × 64` 集群分块、`6` 级流水线、`2` 级 TMEM 累加器缓冲）：

```text
Benchmarking matmul_multicta
============================
    K         multi-CTA    cublas
  512           1096.31   1190.98
 1024           1306.07   1344.48
 2048           1379.80   1374.48
 4096           1444.26   1431.93
 8192           1302.33   1347.82
16384           1292.40   1371.82
```

| 归约维度 $K$ | `matmul_multicta` (TFLOPS) | `cublas` (TFLOPS) | 相对比例 |
| ---: | ---: | ---: | ---: |
| 512 | 1096.31 | 1190.98 | 92.1% |
| 1024 | 1306.07 | 1344.48 | 97.1% |
| **2048** | **1379.80** | 1374.48 | **100.4%** |
| **4096** | **1444.26** | 1431.93 | **100.9%** |
| 8192 | 1302.33 | 1347.82 | 96.6% |
| 16384 | 1292.40 | 1371.82 | 94.2% |

可以看到，即使仅使用这一组固定配置，我们的 Multi-CTA 内核已经完全具备与 cuBLAS 匹敌的实力，并在相当关键的 $K$ 值区间（$K = 2048, 4096$）上**实现了对 cuBLAS 的反超**。如果针对不同矩阵形状进一步挑选最优的分块与集群配置，还可以在更广泛的形状范围内超越 cuBLAS。
