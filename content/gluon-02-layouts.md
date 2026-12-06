本教程系统讲解 **Gluon 中的显式张量布局（Tensor Layouts）**。与高层 Triton 编译器自动推导数据分布不同，Gluon 要求开发者显式管理张量在 GPU 硬件层级（线程块 CTA、Warp、Lane 与寄存器）中的映射方式。通过本教程，你将掌握 `BlockedLayout`、`SliceLayout`、`gl.convert_layout` 以及统一底层的 `DistributedLinearLayout`（线性布局），并通过 1D/2D `memcpy`、非连续张量拷贝与转置拷贝的 SASS 级剖析，深入理解布局如何决定访存合并（Coalescing）、指令调度屏障、跨线程通信与共享内存 Bank Conflict。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/02-layouts.py`，完整保留 100% 官方可运行 Python/Gluon 代码，并对所有文档字符串、注释、布局示意、SASS 分析与实测基准结果进行逐段中文精译与结构化整理。

---

## 一、张量布局基础与 `BlockedLayout`

Gluon 中的所有张量都必须携带布局（Layout）。布局精确指定了张量元素如何在单个线程块（Thread Block / CTA）内的各个线程之间进行分配。张量按照 GPU 的硬件层级依次分布：首先划分到**线程块（Thread Block）**，其次到**线程束（Warp）**，再到单个 Warp 内的**线程通道（Lane）**，最后落实到每个 Lane 的**独立寄存器（Register）**。

张量在线程间总是**均匀分布（Evenly Distributed）**的，即每个线程拥有相同数量的元素。由于 Triton 要求所有分块（Tile）维度均为 2 的幂次，因此每个线程拥有的元素数量也必然是 2 的幂次。

从广义上讲，一个布局定义了一个映射关系，指明给定的 `(register, lane, warp)` 组合对应张量中的哪一个逻辑元素。在 Gluon 中，最常用的布局类型是 **`BlockedLayout`**。`BlockedLayout` 定义了元素如何在与张量同秩（Same Rank）的一个“逻辑块（Block）”中组织。

考虑以下示例：

```python
gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[16, 2],
    warps_per_cta=[2, 2],
    order=[1, 0],
)
```

将 `size_per_thread`、`threads_per_warp` 与 `warps_per_cta` 按维度逐元素相乘，即可得到该布局的**块形状（Block Shape）**：

$$[2 \times 16 \times 2,\; 4 \times 2 \times 2] = [64,\; 16]$$

在该块内部，布局自底向上描述了寄存器、线程与 Warp 三级分块（Tiling）如何覆盖张量的逻辑元素，而 `order` 参数指定了张量各维度被依次平铺（Tiled）的顺序（从最内层变化最快的维度排起）。

### 1.1 线程级子块（`size_per_thread`）与 `order`

在本例中，`size_per_thread=[2, 4]` 表示在每个块内，单个线程拥有一个连续的 `2×4` 张量子块，并以寄存器形式存储在该线程的寄存器文件中。`order=[1, 0]` 表示布局先沿第 1 维（列方向，即行内元素）连续排列，再沿第 0 维（行方向）排列，即**行优先（Row-Major）**顺序。对于单个线程 `T`，其寄存器子块排布如下：

```text
[[T:0, T:1, T:2, T:3],
 [T:4, T:5, T:6, T:7]]
```

可视化布局时，我们常用 `T<lane>:<reg>` 记号标明哪个线程（Warp/Lane）的哪个寄存器映射到张量的哪个元素。注意寄存器编号沿最内层维度递增。

如果将 `order` 改为 `[0, 1]`（**列优先，Col-Major**顺序），同一线程的子块排布则变为：

```text
[[T:0, T:2, T:4, T:6],
 [T:1, T:3, T:5, T:7]]
```

### 1.2 Warp 级子块（`threads_per_warp`）与 CTA 级子块（`warps_per_cta`）

同理，`threads_per_warp=[16, 2]` 指定了如何将单个线程拥有的元素子块进一步平铺，从而组成单个 Warp 所拥有的张量区域。在 `order=[1, 0]` 下，Warp 内的 32 个线程按如下二维网格排布：

```text
[[ T0,  T1],
 [ T2,  T3],
 ...
 [T28, T29],
 [T30, T31]]
```

注意，Warp 线程网格的总尺寸必须严格等于硬件单 Warp 的线程数（对于 NVIDIA GPU 为 `32`，即 $16 \times 2 = 32$）。将上述网格中的每个线程替换为其各自拥有的 `2×4` 寄存器子块，即可得到单个 Warp 在张量元素层面上的完整覆盖图（尺寸为 `32×8`）：

```text
[[ T0:0,  T0:1,  T0:2,  T0:3,  T1:0,  T1:1,  T1:2,  T1:3],
 [ T0:4,  T0:5,  T0:6,  T0:7,  T1:4,  T1:5,  T1:6,  T1:7],
 [ T2:0,  T2:1,  T2:2,  T2:3,  T3:0,  T3:1,  T3:2,  T3:3],
 [ T2:4,  T2:5,  T2:6,  T2:7,  T3:4,  T3:5,  T3:6,  T3:7],
 ...
 [T28:0, T28:1, T28:2, T28:3, T29:0, T29:1, T29:2, T29:3],
 [T28:4, T28:5, T28:6, T28:7, T29:4, T29:5, T29:6, T29:7],
 [T30:0, T30:1, T30:2, T30:3, T31:0, T31:1, T31:2, T31:3],
 [T30:4, T30:5, T30:6, T30:7, T31:4, T31:5, T31:6, T31:7]]
```

继续对 `warps_per_cta=[2, 2]` 重复这一平铺过程，即可获得整个程序实例（CTA，共 $4 \times 32 = 128$ 个线程）在 `64×16` 块内所有张量元素的完整映射。

### 1.3 张量形状与块形状不匹配：分块（Tiling）与广播（Broadcasting）

当张量形状与布局的块形状完全相同时，元素按上述块布局一一对应分布。当两者形状不同时，布局会自动执行**分块（Tiling）**或**广播（Broadcasting）**：

1. **张量大于布局块（Tiling）**：考虑一个 `128x128xf32` 张量。将张量形状除以块形状 `[64, 16]`，得到 `[2, 8]` 的块级网格（共 16 个块）。该块网格同样遵循 `order=[1, 0]` 顺序，通过为每个线程分配更多寄存器来平铺：

```text
[[ B0,  B1,  B2,  B3,  B4,  B5,  B6,  B7],
 [ B8,  B9, B10, B11, B12, B13, B14, B15]]
```

在每个块中，单个线程拥有 `8` 个寄存器；因此在整个 `128×128` 张量上，每个线程总共占用 `8 * 16 = 128` 个寄存器。精准掌握每个张量消耗的寄存器数量，对于管理 GPU 内核的寄存器压力（Register Pressure）与寄存器预算至关重要。

2. **张量小于布局块（Broadcasting）**：考虑一个更小的张量 `32x8xf32`。布局在各层级的分块规模不会改变，因此尽管该张量逻辑上仅有 `32 * 8 = 256` 个元素，它在实际程序实例中仍会占用 `64 * 16 = 1024` 个物理寄存器。张量会沿各个维度按 **Warp $\to$ Thread $\to$ Register** 的先后顺序广播（复制），以填满整个布局块。

将布局块形状 `[64, 16]` 除以张量形状 `[32, 8]`，得到冗余倍率 `[2, 2]`。由于这恰好与 `warps_per_cta=[2, 2]` 相等，意味着 CTA 内的 4 个 Warp 各自持有一份完整的 `32×8` 张量副本，且每个 Warp 内部的 Lane 映射完全相同。从张量元素的视角来看，每个元素由 4 个线程的相同寄存器副本共享持有：

```text
[[  T0:0| T32:0| T64:0| T96:0, ...,   T1:3| T33:3| T65:3| T97:3],
 [  T0:4| T32:4| T64:4| T96:4, ...,   T1:7| T33:7| T65:7| T97:7],
 ...
 [ T30:0| T62:0| T94:0|T126:0, ...,  T31:3| T63:3| T95:3|T127:3]
 [ T30:4| T62:4| T94:4|T126:4, ...,  T31:7| T63:7| T95:7|T127:7]]
```

### 1.4 Gluon 布局家族概览

Gluon 中存在多种不同类型的布局：许多是面向特定硬件指令的专用布局（例如调用 Tensor Core 的 MMA 指令所需的 `DotOperandLayout`、`NVMMADistributedLayout` 以及共享内存端的 `NVMMASharedLayout` / `SwizzledSharedLayout`），还有一些用于表达经由 `expand_dims`、`broadcast`、`reshape`、`join`、`split` 等张量形状变换产生的结果布局（如 `SliceLayout`）。更多底层属性定义可参阅 Triton 源码中的 `TritonGPUAttrDefs.td`。

`BlockedLayout` 是 Gluon 中最常见的通用布局，主要用于表达**全局内存合并访问（Coalesced Global Memory Access）**布局，以及在 NVIDIA Blackwell GPU 上表示存储于**张量内存（Tensor Memory, TMEM）**中张量的特定寄存器布局。

掌握了 `BlockedLayout` 的基本原理后，下面我们扩展上一篇教程中的 `memcpy` 示例，让每个程序实例（Program）利用 `BlockedLayout` 搬运一整块张量而非单个标量，实测布局对内核性能的真实影响。

---

## 二、一维 `memcpy_1d` 内核与布局性能剖析

### 2.1 模块导入与分段运行控制

以下代码用于导入依赖并定义 `_enabled(label)` 辅助函数：直接运行 `python 02-layouts.py` 会执行全部实验；也可通过命令行参数（如 `python 02-layouts.py R_vs_throughput,LDG_STG_instructions`）有选择地运行指定章节。

```python
import pytest
import torch
import triton
from functools import partial
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

# %%
# This is a helper for toggling specific parts of the tutorial. Run the tutorial
# with `python 02-layouts.py` to run everything, but you can select specific
# parts with `python 02-layouts.py R_vs_throughput,LDG_STG_instructions`.


def _enabled(label):
    from sys import argv
    return len(argv) == 1 or label in argv[1].split(",")
```

### 2.2 参数化布局的 `memcpy_1d_kernel`

我们将 `layout` 作为编译期常量参数传入内核，以便针对同一内核逻辑测试不同布局。每个程序实例复制一个 `XBLOCK` 大小的数据块，并通过 `layout` 将工作量分发到 CTA 内的所有线程。

```python
# %%
# Parameterize the kernel over the layout so we can test different layouts. Each
# program copies a block of data, but we will use the layout to distribute
# the work over all the threads.


@gluon.jit
def memcpy_1d_kernel(in_ptr, out_ptr, xnumel, XBLOCK: gl.constexpr, layout: gl.constexpr):
    pid = gl.program_id(0)
    start = pid * XBLOCK

    # The main difference between writing this kernel in Triton and Gluon is
    # we need to specify the layout of the 1D tensor. Layouts are propagated
    # forwards through type inference, so we only need to specify the layout for
    # the indices tensor.
    indices = gl.arange(0, XBLOCK, layout=layout)

    offsets = start + indices
    in_ptrs = in_ptr + offsets
    mask = offsets < xnumel

    value = gl.load(in_ptrs, mask=mask)
    out_ptrs = out_ptr + offsets
    gl.store(out_ptrs, value, mask=mask)


def memcpy_1d_impl(input, output, XBLOCK, layout, num_warps):
    xnumel = input.numel()
    grid = (triton.cdiv(xnumel, XBLOCK), )
    compiled_kernel = memcpy_1d_kernel[grid](input, output, xnumel, XBLOCK, layout, num_warps=num_warps)
    return compiled_kernel
```

**关键语义说明**：在 Gluon 与标准 Triton 中编写该内核的最大区别在于——我们必须显式指定 1D 张量的布局。由于**布局会通过类型推断（Type Inference）向前传播**，因此只需在 `gl.arange(0, XBLOCK, layout=layout)` 处指定索引张量 `indices` 的布局，后续的 `offsets`、`in_ptrs`、`mask`、`value` 与 `out_ptrs` 均会自动继承该布局。

### 2.3 一维布局空间与吞吐量基准框架

我们沿用上一篇教程中取得最佳性能的分块尺寸 `XBLOCK=2048` 开展测试。对于一维张量，在固定 `num_warps=4` 的前提下，合法的 `BlockedLayout` 选择非常有限，仅能取如下形式（其中 `R` 为 2 的幂次）：

```python
gl.BlockedLayout(
    size_per_thread=[R],
    threads_per_warp=[32],
    warps_per_cta=[4],
    order=[0],
)
```

下面给出吞吐量换算、基准测试与单元测试代码（测试张量规模为 `2 << 30` 个 FP32 元素，即 8 GB 读 + 8 GB 写 = 16 GB 总带宽流量）：

```python
def get_throughput(input, ms):
    tbytes = (2 * input.numel() * input.element_size() >> 30) / 1024
    return tbytes / (ms * 1e-3)


def bench_memcpy_impl(input, output, impl):
    compiled_kernel = impl(input, output)
    fn = lambda: impl(input, output)
    ms = triton.testing.do_bench(fn)
    return compiled_kernel, get_throughput(input, ms)


def bench_memcpy(impl):
    torch.manual_seed(0)
    xnumel = 2 << 30
    input = torch.randn(xnumel, device="cuda")
    output = torch.empty_like(input)

    return bench_memcpy_impl(input, output, impl)


@pytest.mark.parametrize("XBLOCK", [128, 256])
@pytest.mark.parametrize("xnumel", [200, 1000])
@pytest.mark.parametrize("num_warps", [4])
def test_memcpy_1d(XBLOCK, xnumel, num_warps):
    torch.manual_seed(0)
    input = torch.randn(xnumel, device="cuda")
    output = torch.empty_like(input)
    layout = gl.BlockedLayout([1], [32], [num_warps], [0])
    memcpy_1d_impl(input, output, XBLOCK, layout, num_warps=num_warps)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

### 2.4 `R` 与显存带宽吞吐量的关系及 SASS 级剖析

在 `XBLOCK=2048` 且 `num_warps=4`（共 128 线程）的条件下，不引入冗余广播值所能选择的最大每线程连续元素数为 $R = 2048 / 128 = 16$。以下脚本扫描 $R \in \{1, 2, 4, 8, 16\}$ 并打印对应内核的 SASS `LDG.E` / `STG.E` 指令：

```python
# %%
# By choosing XBLOCK=2048, the largest value we can pick for R without
# incurring redundant values is R=16.

if __name__ == "__main__" and _enabled("R_vs_throughput"):
    print("R vs. Throughput")
    print("================")
    XBLOCK = 2048
    num_warps = 4
    kernel = partial(memcpy_1d_impl, XBLOCK=XBLOCK, num_warps=num_warps)
    compiled_kernels = []
    for i in range(0, 5):
        R = 2**i
        layout = gl.BlockedLayout([R], [32], [num_warps], [0])
        impl = partial(kernel, layout=layout)
        compiled_kernel, throughput = bench_memcpy(impl)
        compiled_kernels.append((R, compiled_kernel))
        print(f"R={R:<3} {throughput:.3f} TB/s")
    print()
```

在 NVIDIA GB200 上运行上述测试，得到的实测结果如下：

```text
R=1   6.574 TB/s
R=2   6.476 TB/s
R=4   6.474 TB/s
R=8   6.502 TB/s
R=16  6.214 TB/s
```

可以看到，布局确实对内核吞吐量产生了可观测的影响。为了深究底层原因，我们导出编译产物的 SASS 汇编并筛选全局内存加载/存储指令（`LDG.E` / `STG.E`）：

```python
if __name__ == "__main__" and _enabled("LDG_STG_instructions"):
    print("LDG/STG instructions")
    print("====================")
    for R, compiled_kernel in compiled_kernels:
        print(f"\nR={R}")
        print("==========")
        sass = compiled_kernel.asm["sass"]
        for line in sass.split("\n"):
            if "LDG.E" in line or "STG.E" in line:
                print(line)
    print()
```

从 SASS 中可以清晰看出，布局直接决定了全局内存读写的**向量化宽度（Vectorization）**与**地址步幅（Striding）**：

| $R$ | 单线程子块总位宽 `width` (bit) | 单条指令向量化长度 `vec_len` (bit) | 每块内发射 Load 次数 `n_loads` | 同线程相邻 Load 地址步幅 `stride` |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `32` | `32` | `1` | `0x00` |
| `2` | `64` | `64` | `1` | `0x00` |
| `4` | `128` | `128` | `1` | `0x00` |
| `8` | `256` | `128` | `2` | `0x10` |
| `16` | `512` | `128` | `4` | `0x10` |

**微架构原理解析**：

1. **缓存行与 32B 扇区合并（Coalescing）**：现代 NVIDIA GPU 拥有 **128 字节缓存行（Cache Line）**，每条缓存行进一步划分为 4 个 **32 字节扇区（Sector）**。扇区是全局内存访问的最小硬件事务粒度；GPU 会通过将同一 Warp 内连续线程的访存请求“合并（Coalescing）”到相同扇区，从而最小化扇区访问总数。当 `R=1` 时，单条 `LDG.E` 指令在 Warp 级别恰好读取 $32 \times 4\text{ B} = 128$ 字节连续全局内存，严丝合缝地落入单个 128B 缓存行内（注意 PyTorch 分配的张量默认按 **256 字节对齐**）。
2. **指令调度屏障（Scoreboard Barrier）与细粒度发射重叠**：将 `R` 增大至 `2` 或 `4` 虽然加宽了单条 `LDG.E` 指令位宽，且总 32B 扇区访问次数保持不变，却反而略微降低了吞吐量。除硬件微架构细节外，观察 SASS 指令左侧的控制码注解可以揭示一个关键因素：

```text
16:1:2:-:1	@!P0 LDG.E R0, desc[UR4][R8.64];
--:-:3:-:1	@!P0 LDG.E R15, desc[UR4][R4.64];
--:-:4:-:1	@!P0 LDG.E R17, desc[UR4][R4.64+0x200];
...
08:0:-:-:1	@!P0 STG.E desc[UR4][R6.64], R15;
16:0:-:-:1	@!P0 STG.E desc[UR4][R6.64+0x200], R17;
04:0:-:-:1	@!P0 STG.E desc[UR4][R6.64+0x400], R19;
```

上述左侧注解的 5 个字段含义依次为：

```text
wait_mask : read_barrier : write_barrier : yield : stall
```

由于加载指令需要将显存数据写入目标寄存器，每条 `LDG.E` 会设置一个 **`write_barrier`**（如编号 `2`、`3`、`4`）；随后的 `STG.E` 存储指令携带对应的 **`wait_mask`**（如 `08` 对应位 3、`16` 对应位 4），必须阻塞等待相应 `write_barrier` 清除后才能发射。当使用更小粒度的加载指令（`R=1`）时，首批数据返回并解除 `write_barrier` 的时刻更早，从而使后续的 `STG.E` 指令能够更早启动执行、与其余加载请求形成更紧密的流水线重叠。

至于在 `XBLOCK=2048` 时为何 `R=8` 略快于 `R=2` 与 `R=4`，在没有硬件性能剖析器（Profiler，如 Nsight Compute）的情况下难以单凭汇编定论；我们可以先扩展扫描不同的 `XBLOCK` 尺寸进行验证：

```python
if __name__ == "__main__" and _enabled("XBLOCK_R_vs_throughput"):
    print("(XBLOCK, R) vs. Throughput")
    print("==========================")
    num_warps = 4

    print("XBLOCK   ", end=" ")
    for i in range(0, 5):
        print(f"R={2**i:<3}", end=" ")
    print()

    for j in range(10, 15):
        XBLOCK = 2**j
        print(f"{XBLOCK:<8}", end=" ")
        kernel = partial(memcpy_1d_impl, XBLOCK=XBLOCK, num_warps=num_warps)
        for i in range(0, 5):
            R = 2**i
            layout = gl.BlockedLayout([R], [32], [num_warps], [0])
            impl = partial(kernel, layout=layout)
            compiled_kernel, throughput = bench_memcpy(impl)
            print(f"{throughput:.3f}", end=" ")
        print()
    print()
```

多组 `XBLOCK` 下的实测结果表明，`R=8` 并非总是优于 `R=2` 和 `R=4`：

```text
XBLOCK    R=1   R=2   R=4   R=8   R=16
1024     6.566 6.548 6.542 6.550 5.226
2048     6.572 6.474 6.474 6.504 6.218
4096     6.554 6.492 6.454 6.396 6.182
8192     6.606 6.532 6.482 6.478 6.176
16384    6.522 6.556 6.486 6.510 6.146
```

综合来看，`R=1` 搭配 `XBLOCK=8192` 取得了最高的 `6.606 TB/s` 带宽。实际工程中，可以根据需要在更大范围内对这类参数执行自动调优（Autotune）。

---

## 三、二维张量与 `SliceLayout`：合并访存、转置退化与非连续拷贝

对于高维张量，选错布局的代价要严苛得多，因为高维张量很容易以非连续步幅方式被访问。我们通过 **2D `memcpy`** 来展示这一点。

### 3.1 `SliceLayout` 的构造与零开销广播机制

对带步幅（Strided）的 2D 张量进行索引时，我们通常先分别构造行方向与列方向的 1D 偏移量，再乘以各自步幅，最后通过广播相加组合成 2D 偏移矩阵。最终的 2D 偏移矩阵拥有一个 2D `BlockedLayout`，而用于构造它的两个 1D 偏移向量则必须采用对应的 **`SliceLayout`**：

```python
gl.SliceLayout(dim=1, parent=layout)
```

`SliceLayout` 是通过从父布局（`parent`）中**丢弃指定维度 `dim`** 而得到的降维布局。以前文的 2D `BlockedLayout` 为例：

```python
layout = gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[16, 2],
    warps_per_cta=[2, 2],
    order=[1, 0],
)
```

其原始 Warp 级二维元素映射为：

```text
[[ T0:0,  T0:1,  T0:2,  T0:3,  T1:0,  T1:1,  T1:2,  T1:3],
 [ T0:4,  T0:5,  T0:6,  T0:7,  T1:4,  T1:5,  T1:6,  T1:7],
 [ T2:0,  T2:1,  T2:2,  T2:3,  T3:0,  T3:1,  T3:2,  T3:3],
 [ T2:4,  T2:5,  T2:6,  T2:7,  T3:4,  T3:5,  T3:6,  T3:7],
 ...
 [T28:0, T28:1, T28:2, T28:3, T29:0, T29:1, T29:2, T29:3],
 [T28:4, T28:5, T28:6, T28:7, T29:4, T29:5, T29:6, T29:7],
 [T30:0, T30:1, T30:2, T30:3, T31:0, T31:1, T31:2, T31:3],
 [T30:4, T30:5, T30:6, T30:7, T31:4, T31:5, T31:6, T31:7]]
```

沿 `dim=1` 构造 `SliceLayout` 的过程可分为两步：

1. **沿被丢弃维度折叠（Collapse）**：将每一行内所有元素的线程-寄存器归属合并到一起：

```text
[  T0:0| T0:1| T0:2| T0:3| T1:0| T1:1| T1:2| T1:3,
   T0:4| T0:5| T0:6| T0:7| T1:4| T1:5| T1:6| T1:7,
   T2:0| T2:1| T2:2| T2:3| T3:0| T3:1| T3:2| T3:3,
   T2:4| T2:5| T2:6| T2:7| T3:4| T3:5| T3:6| T3:7,
 ...
  T28:0|T28:1|T28:2|T28:3|T29:0|T29:1|T29:2|T29:3,
  T28:4|T28:5|T28:6|T28:7|T29:4|T29:5|T29:6|T29:7,
  T30:0|T30:1|T30:2|T30:3|T31:0|T31:1|T31:2|T31:3,
  T30:4|T30:5|T30:6|T30:7|T31:4|T31:5|T31:6|T31:7]
```

2. **消除单线程内的冗余寄存器映射**：同一线程无需在多个寄存器中保存同一 1D 元素的副本，去重后重新编号为：

```text
[  T0:0| T1:0,
   T0:1| T1:1,
   T2:0| T3:0,
   T2:1| T3:1,
 ...
  T28:0|T29:0,
  T28:1|T29:1,
  T30:0|T31:0,
  T30:1|T31:1]
```

这一布局也正是对上述 2D 张量沿 `dim=1` 执行**归约（Reduction）**后自然产生的结果布局——可以看到归约结果中的每一个元素都被广播保存在两个相邻线程（如 `T0` 与 `T1`）中。

反之，当我们需要将 1D 张量扩展（`expand_dims` + `broadcast`）为 2D 张量时，只需让 1D 张量采用 `SliceLayout`，然后执行逆变换：在每个线程内将 1D 元素的逻辑引用复制到行内各位置直至填满目标尺寸。由于这一过程完全发生在**虚拟寄存器（Virtual Registers）**层面，因此在 Gluon 中基于 `SliceLayout` 的广播是**零运行时代价（Zero-Cost）**操作。

### 3.2 `memcpy_2d_kernel` 实现与正确性测试

```python
@gluon.jit
def memcpy_2d_kernel(in_ptr, out_ptr,  #
                     xnumel, ynumel, xstride_in, ystride_in, xstride_out, ystride_out,  #
                     layout: gl.constexpr, XBLOCK: gl.constexpr, YBLOCK: gl.constexpr):
    pid_x = gl.program_id(0)
    pid_y = gl.program_id(1)

    start_x = pid_x * XBLOCK
    start_y = pid_y * YBLOCK
    # For the 1D indices, use a SliceLayout along the dimensions we will expand.
    indices_x = start_x + gl.arange(0, XBLOCK, layout=gl.SliceLayout(dim=1, parent=layout))
    indices_y = start_y + gl.arange(0, YBLOCK, layout=gl.SliceLayout(dim=0, parent=layout))

    # expand_dims along the slice dimension returns a tensor with the parent
    # layout, so this yields [XBLOCK, 1] and [1, YBLOCK] tensors with the same
    # layout which can be broadcasted together to [XBLOCK, YBLOCK].
    in_offsets = xstride_in * indices_x[:, None] + ystride_in * indices_y[None, :]
    out_offsets = xstride_out * indices_x[:, None] + ystride_out * indices_y[None, :]

    # Compute the mask the same way: select for indices along each dimension
    # that are in bounds and broadcast them together.
    mask = (indices_x[:, None] < xnumel) & (indices_y[None, :] < ynumel)

    value = gl.load(in_ptr + in_offsets, mask=mask)
    gl.store(out_ptr + out_offsets, value, mask=mask)


def memcpy_2d_impl(input, output, XBLOCK, YBLOCK, layout, num_warps):
    xnumel, ynumel = input.shape
    grid = (triton.cdiv(xnumel, XBLOCK), triton.cdiv(ynumel, YBLOCK))
    # Pass the strides of the input and output tensors into the kernel. The
    # compiler will specialize the kernel if any of the strides are 1, which is
    # common for the inner dimension of tensors.
    compiled_kernel = memcpy_2d_kernel[grid](  #
        input, output, xnumel, ynumel,  #
        *input.stride(), *output.stride(),  #
        layout, XBLOCK, YBLOCK, num_warps=num_warps)
    return compiled_kernel


@pytest.mark.parametrize("XBLOCK, YBLOCK", [(128, 256), (256, 128)])
@pytest.mark.parametrize("xnumel, ynumel", [(100, 2000), (1000, 200)])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("num_warps", [4])
def test_memcpy_2d(XBLOCK, YBLOCK, xnumel, ynumel, transposed, num_warps):
    torch.manual_seed(0)
    input = torch.randn((xnumel, ynumel), device="cuda")
    output = torch.empty_like(input)
    # Transposing the tensor makes it non-contiguous along the inner dimension.
    input = input.T if transposed else input
    output = output.T if transposed else output
    layout = gl.BlockedLayout([1, 1], [1, 32], [1, num_warps], [1, 0])
    memcpy_2d_impl(input, output, XBLOCK, YBLOCK, layout, num_warps=num_warps)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

**代码注释要点**：
- 对 `indices_x`（沿 `dim=1` 切片）执行 `[:, None]` 扩展维度后，其布局自动还原为父布局 `layout`，形状为 `[XBLOCK, 1]`；同理 `indices_y[None, :]` 也还原为相同的父布局 `layout`，形状为 `[1, YBLOCK]`。两者拥有完全一致的布局，因而可直接无损广播相加得到 `[XBLOCK, YBLOCK]` 的偏移矩阵与边界掩码 `mask`。
- 将输入和输出的各维步幅显式传入内核后，若某维度步幅等于 `1`（内层连续维度的常见情形），Triton/Gluon 编译器会自动触发 `stride == 1` 的编译期特化（Specialization），消除乘法指令。

### 3.3 2D 布局选择与转置导致的性能骤降及修复

基于我们在 1D 实验中得到的结论，无需盲目自动调优，我们可以直接选取已知高效的布局：假设 2D 张量底层是连续内存块，通过设置 `XBLOCK=1`、`YBLOCK=2048` 与 `BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])`，使每个程序实例处理一个行向量，行为等价于 1D 中的 `R=1` 布局。

```python
# %%
# Instead of autotuning, we should just pick the layout we know will work based
# based on our findings in 1D. Assuming the 2D tensor is just a contiguous
# memory block underneath, we can try to reduce the 2D memcpy into a 1D memcpy.


def bench_memcpy_2d(impl, transposed=False):
    # 8 GB tensor, but spread across 2 dimensions.
    xnumel = 32 * 1024
    ynumel = 64 * 1024
    input = torch.randn((xnumel, ynumel), device="cuda")
    output = torch.empty_like(input)
    input = input.T if transposed else input
    output = output.T if transposed else output
    return bench_memcpy_impl(input, output, impl)


# %%
# Choosing XBLOCK=1 means each program will process a row vector, and we can
# pick a blocked layout that behaves the same as the R=1 layout does in 1D.

if __name__ == "__main__" and _enabled("memcpy_2d_layout"):
    print("Benchmarking 2D memcpy")
    print("======================")
    XBLOCK = 1
    YBLOCK = 2048
    layout = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    impl = partial(memcpy_2d_impl, XBLOCK=XBLOCK, YBLOCK=YBLOCK, layout=layout, num_warps=4)
    _, throughput = bench_memcpy_2d(impl)
    print(f"Throughput: {throughput:.3f} TB/s")
```

该配置测得 **`6.260 TB/s`**，比 1D `memcpy` 慢约 5%（部分源于更复杂的二维索引算术等因素）。然而，我们的 2D 内核还面临一个更严重的问题：**最优布局强依赖于全局内存中张量的实际排布**。当我们把输入（及输出）转置（`transposed=True`）时：

```python
if __name__ == "__main__" and _enabled("memcpy_2d_layout"):
    _, throughput = bench_memcpy_2d(impl, transposed=True)
    print(f"Transposed throughput: {throughput:.3f} TB/s")
```

性能断崖式跌落至 **`0.774 TB/s`**！原因在于张量转置后，内层维度（`dim=1`）不再连续，Warp 内 32 个相邻线程的访存地址跨度极大，**完全丧失合并访存（No Coalescing）**。只需将分块尺寸与布局同步转置为 `XBLOCK=2048, YBLOCK=1` 与 `BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])`，性能立即恢复：

```python
if __name__ == "__main__" and _enabled("memcpy_2d_layout"):
    layout = gl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
    impl = partial(memcpy_2d_impl, XBLOCK=2048, YBLOCK=1, layout=layout, num_warps=4)
    _, throughput = bench_memcpy_2d(impl, transposed=True)
    print(f"Fixed throughput: {throughput:.3f} TB/s")
    print()
```

修复后的吞吐量达到 **`6.590 TB/s`**，甚至略高于 1D `memcpy`！

**为何在相同单程序访存模式下，转置与非转置版本仍存在性能差异（6.590 vs 6.260 TB/s）？**
在两种配对情形下，单个程序实例访问全局内存的模式完全一致；吞吐量差异源自 **2D Grid 中程序块在 GPU 上的硬件调度顺序**，进而影响了数据访问局部性（Data Locality）。即便每个程序块访问互不重叠的独立数据，GPU 缓存层次结构中的诸多硬件机制仍然偏好空间局部性——例如虚拟地址翻译表缓存（**TLB**），以及 H100/Blackwell 上划分为多个互联分区的 **L2 Cache** 架构。在后续教程（Gluon 07）中，我们将深入探索持久内核（Persistent Kernels）如何精细掌控块调度顺序以进一步压榨性能。

### 3.4 2D `memcpy` 的核心优势：非连续张量拷贝（对比 `torch.Tensor.contiguous`）

1D `memcpy` 虽然性能更稳定，但仅当输入**和**输出均为连续内存视图时才适用；2D `memcpy` 的真正威力体现在处理**非连续（Non-Contiguous）或特殊步幅视图**张量。例如，我们对一个 8 GB 张量隔行切片（`input[::2]`）并将其拷贝至连续输出张量——这在语义上等价于 PyTorch 的 `input.contiguous()`：

```python
if __name__ == "__main__" and _enabled("memcpy_2d_contig"):
    print("Non-contiguous memcpy")
    print("=====================")
    # 8 GB tensor.
    xnumel = 32 * 1024
    ynumel = 64 * 1024
    input = torch.randn((xnumel, ynumel), device="cuda")
    # Take a view over every other row.
    input = input[::2]
    output = torch.empty_like(input)
    assert not input.is_contiguous() and output.is_contiguous()

    # Benchmark 2D memcpy.
    layout = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    impl = partial(memcpy_2d_impl, XBLOCK=1, YBLOCK=2048, layout=layout, num_warps=4)
    _, throughput = bench_memcpy_impl(input, output, impl)
    print(f"2D memcpy: {throughput:.3f} TB/s")

    # Benchmark PyTorch contiguous.
    fn = lambda: input.contiguous()
    ms = triton.testing.do_bench(fn)
    throughput = get_throughput(input, ms)
    print(f"torch.Tensor.contiguous: {throughput:.3f} TB/s")

    # We can eke out even more performance by using the transposed "trick".
    layout = gl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
    impl = partial(memcpy_2d_impl, XBLOCK=2048, YBLOCK=1, layout=layout, num_warps=4)
    _, throughput = bench_memcpy_impl(input.T, output.T, impl)
    print(f"2D memcpy (transposed): {throughput:.3f} TB/s")
    print()
```

GB200 实测结果如下：

```text
2D memcpy: 6.258 TB/s
torch.Tensor.contiguous: 2.946 TB/s
2D memcpy (transposed): 6.398 TB/s
```

即使输入张量具有非连续步幅，我们的 2D `memcpy` 依然保持接近硬件带宽极限的高吞吐量，比 PyTorch 原生 `contiguous()` 快 **2 倍以上**；结合前述“转置调度技巧”（对 `input.T, output.T` 使用列优先布局与 2D 网格调度），还能进一步提升至 `6.398 TB/s`。

---

## 四、异构输入/输出布局与 `gl.convert_layout`

如果输入张量与输出张量在全局内存中具有**相反的内存布局**（即一个沿 `dim=1` 连续、另一个沿 `dim=0` 连续，实质上执行矩阵转置拷贝），情况会如何？

```python
if __name__ == "__main__" and _enabled("memcpy_2d_inout"):
    print("2D memcpy in/out layouts")
    print("=========================")

    # Input is contiguous along dim 1.
    input = torch.randn((32 * 1024, 32 * 1024), device="cuda")

    # Output is contiguous along dim 0.
    output = torch.empty((input.shape[1], input.shape[0]), device="cuda").T

    # order=[1, 0]
    layout = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    impl = partial(memcpy_2d_impl, XBLOCK=1, YBLOCK=2048, layout=layout, num_warps=4)
    _, throughput = bench_memcpy_impl(input, output, impl)
    print(f"2D memcpy (order=[1, 0]): {throughput:.3f} TB/s")

    # order=[0, 1]
    layout = gl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
    impl = partial(memcpy_2d_impl, XBLOCK=2048, YBLOCK=1, layout=layout, num_warps=4)
    _, throughput = bench_memcpy_impl(input, output, impl)
    print(f"2D memcpy (order=[0, 1]): {throughput:.3f} TB/s")
```

此时无论选择哪一种单一布局，读和写中必有一侧完全无法合并访存，性能极其惨淡：

```text
2D memcpy (order=[1, 0]): 0.978 TB/s
2D memcpy (order=[0, 1]): 1.674 TB/s
```

### 4.1 独立推导输入/输出布局并执行片上布局转换

解决方案是为 `gl.load` 和 `gl.store` 分别使用与各自全局张量步幅相匹配的独立布局：

```python
def get_layout_for_gmem_access(tensor, num_warps):
    if len(tensor.shape) == 1:
        return gl.BlockedLayout([1], [32], [num_warps], [0])

    assert len(tensor.shape) == 2, "only 1D and 2D tensors are supported"
    assert 1 in tensor.stride(), "expected at least 1 contiguous dimension"
    if tensor.stride(1) == 1:
        return gl.BlockedLayout([1, 1], [1, 32], [1, num_warps], [1, 0])
    else:
        return gl.BlockedLayout([1, 1], [32, 1], [num_warps, 1], [0, 1])
```

然而，这意味着从全局内存加载得到的 Gluon 张量所携带的布局（`layout_in`）与写出所需的布局（`layout_out`）不一致，因此必须在内核中显式执行**布局转换（Layout Conversion）**。

**布局转换的性能代价与权衡**：
- 布局转换可能是开销较高的操作，因为它往往触发跨线程甚至跨 Warp 的数据重排。
- **跨 Warp 的数据移动必须借助共享内存（Shared Memory, SMEM）中转**，而共享内存是 GPU 上极为宝贵的片上资源。在布局转换中占用过多共享内存可能会降低 SM 占用率（Occupancy），并挤压最大软件流水线深度（Maximum Pipeline Depth）——我们将在下一篇教程（软件流水线与异步拷贝）中深入探讨这一点。
- 尽管如此，在当前转置拷贝场景中，布局转换的开销无法避免，且**远低于非合并全局内存访问带来的带宽灾难**。同时，由于输入与输出分别沿不同维度进行合并访存，我们必须放弃 `1×2048` 这样的细长条分块，改用**近正方形分块**（如 `XBLOCK=128, YBLOCK=128`），确保行、列两个方向均具备足够的连续访存宽度。

```python
@gluon.jit
def get_mask_and_offsets(start_x, start_y, xnumel, ynumel, xstride, ystride,  #
                         XBLOCK: gl.constexpr, YBLOCK: gl.constexpr, layout: gl.constexpr):
    indices_x = start_x + gl.arange(0, XBLOCK, layout=gl.SliceLayout(dim=1, parent=layout))
    indices_y = start_y + gl.arange(0, YBLOCK, layout=gl.SliceLayout(dim=0, parent=layout))

    mask = (indices_x[:, None] < xnumel) & (indices_y[None, :] < ynumel)
    offsets = xstride * indices_x[:, None] + ystride * indices_y[None, :]
    return mask, offsets


@gluon.jit
def memcpy_2d_inout_kernel(in_ptr, out_ptr,  #
                           xnumel, ynumel, xstride_in, ystride_in, xstride_out, ystride_out,  #
                           layout_in: gl.constexpr, layout_out: gl.constexpr,  #
                           XBLOCK: gl.constexpr, YBLOCK: gl.constexpr):
    pid_x = gl.program_id(0)
    pid_y = gl.program_id(1)

    start_x = pid_x * XBLOCK
    start_y = pid_y * YBLOCK

    # We need two sets of indices and masks for each layout. If the layouts
    # happen to be the same, the compiler will optimize away the extra code and
    # layout conversion.
    mask_in, in_offsets = get_mask_and_offsets(start_x, start_y, xnumel, ynumel, xstride_in, ystride_in,  #
                                               XBLOCK, YBLOCK, layout_in)
    mask_out, out_offsets = get_mask_and_offsets(start_x, start_y, xnumel, ynumel, xstride_out, ystride_out,  #
                                                 XBLOCK, YBLOCK, layout_out)

    value = gl.load(in_ptr + in_offsets, mask=mask_in)

    # Use `gl.convert_layout` to perform layout conversions.
    value = gl.convert_layout(value, layout_out)

    gl.store(out_ptr + out_offsets, value, mask=mask_out)


def memcpy_2d_inout(input, output, num_warps=4):
    assert input.shape == output.shape, "input and output must have the same shape"
    XBLOCK = 128
    YBLOCK = 128
    layout_in = get_layout_for_gmem_access(input, num_warps)
    layout_out = get_layout_for_gmem_access(output, num_warps)
    grid = (triton.cdiv(input.shape[0], XBLOCK), triton.cdiv(input.shape[1], YBLOCK))
    return memcpy_2d_inout_kernel[grid](  #
        input, output,  #
        input.shape[0], input.shape[1],  #
        *input.stride(), *output.stride(),  #
        layout_in, layout_out,  #
        XBLOCK, YBLOCK, num_warps=num_warps)


@pytest.mark.parametrize("xnumel, ynumel", [(300, 400)])
@pytest.mark.parametrize("transpose_in, transpose_out", [(True, False), (False, True)])
def test_memcpy_2d_inout(xnumel, ynumel, transpose_in, transpose_out):
    torch.manual_seed(0)
    if transpose_in:
        input = torch.randn((ynumel, xnumel), device="cuda").T
    else:
        input = torch.randn((xnumel, ynumel), device="cuda")
    if transpose_out:
        output = torch.empty((ynumel, xnumel), device="cuda").T
    else:
        output = torch.empty((xnumel, ynumel), device="cuda")
    memcpy_2d_inout(input, output)
    torch.testing.assert_close(input, output, atol=0, rtol=0)


if __name__ == "__main__" and _enabled("memcpy_2d_inout"):
    _, throughput = bench_memcpy_impl(input, output, memcpy_2d_inout)
    print(f"2D memcpy (in/out layouts): {throughput:.3f} TB/s")
```

**代码注释要点**：内核为输入与输出分别计算两套 `mask` 与 `offsets`，并通过 `gl.convert_layout(value, layout_out)` 在加载与写回之间完成布局转换；如果运行时传入的 `layout_in` 与 `layout_out` 恰好相同，编译器会自动优化消除冗余索引计算与布局转换。

在 GB200 上实测该双布局转置拷贝内核，吞吐量大幅跃升至 **`4.814 TB/s`**（相比单一布局的 `0.978 TB/s` 提升近 **5 倍**）：

```text
2D memcpy (in/out layouts): 4.814 TB/s
```

注意，此时整体吞吐量（`4.814 TB/s` 对比纯拷贝的 `~6.5 TB/s`）中已包含了片上布局转换的显式同步与中转开销。在后续教程中，我们将学习如何借助异步拷贝与软件流水线隐藏这一开销。

---

## 五、布局的更多性能影响与线性布局（Linear Layouts）

除了全局内存合并访问外，布局还在以下多个关键维度深刻影响 GPU 内核性能：

### 5.1 归约、扫描与 Gather 中的跨线程通信

任何可能需要跨线程或跨 Warp 通信的操作——例如归约（Reduction）、前缀扫描（Scan）、聚集（Gather）乃至布局转换本身——若能选择合适的输入布局以减少通信量，执行效率都会显著提升。

假设我们需要对一个 `128x128xf32` 张量沿内层维度（行内）执行归约：

- **方案 A（全局内存加载常用布局）**：
  ```python
  gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
  ```
  在此布局下，同一行内的 128 个元素分散在 4 个 Warp 的全部 128 个不同线程中。编译器必须先在每个 Warp 内部生成**蝶形洗牌指令（Butterfly Shuffles）**完成 32 线程归约，再选出一个 Leader Warp 通过**共享内存**把每行剩余的 4 个部分和规约合并。

- **方案 B（线程独占行布局）**：
  ```python
  gl.BlockedLayout([1, 128], [32, 1], [4, 1], [0, 1])
  ```
  在此布局下，128 个线程中的每个线程恰好独占张量的完整一行，因此行内归约完全在线程本地寄存器内完成，**无需任何跨线程通信**。

**工程权衡准则**：与全局内存访存不同，Gluon/Triton 编译器本身已经非常擅长针对任意输入布局生成高效的归约或扫描代码；因此，为了归约而先执行一次显式 `gl.convert_layout` 通常反而得不偿失（布局转换本身代价更高）。但在多种候选布局拥有相同上游代价时，应优先选择对归约更友好的布局。

### 5.2 共享内存读写与 Bank Conflict

对共享内存（Shared Memory）的读写性能**同时受共享内存布局（SMEM Layout）与张量寄存器布局（Register Layout）的双重影响**。这是因为共享内存按固定宽度的 **Bank（存储体，NVIDIA GPU 为 32 个 4 字节 Bank）**组织，每个周期每个 Bank 仅能为同一 Warp 服务一个地址请求。尽管编译器会尽量生成低冲突代码，但最终的 **Bank Conflict 次数**依然从根本上受制于所选的共享内存与寄存器布局（后续教程将详细介绍通过 `SwizzledSharedLayout` 与 `NVMMASharedLayout` 彻底消除 Bank Conflict）。

### 5.3 非规范表示与 `assert_trivial=True`

在 Gluon 中，布局**没有唯一的规范表示（No Canonical Layout Representation）**——多种语法形式不同的布局可以表达完全相同的张量元素映射。例如，以下两个布局在数学上完全等价：

```python
gl.BlockedLayout([1], [32], [4], [0])
gl.SliceLayout(1, gl.BlockedLayout([1, 1], [32, 1], [4, 1], [1, 0]))
```

当你确信两个布局完全等价，或者转换过程至多只需要在单线程内部重排寄存器（即编译期重命名，**零硬件运行代价**）时，可以传入 `assert_trivial=True` 让编译器进行静态校验，防止意外引入昂贵的跨线程/共享内存开销：

```python
gl.convert_layout(x, layout, assert_trivial=True)
```

### 5.4 统一底层数学模型：`DistributedLinearLayout`（线性布局）

尽管 Gluon 的高层布局没有单一规范语法，但**所有 Gluon 布局都可以统一表示为线性布局（Linear Layouts）**。线性布局是 Gluon 中表达能力最强、最通用的布局表示形式——它能够表达零运行时代价的 `split`、`join`、`reshape` 与 `permute` 等复杂张量变换（但由于相对底层、抽象度高，日常编写中较少直接手写）。

关于线性布局的数据结构与数学理论，请参阅 Triton 源码 `include/triton/Tools/LinearLayout.h` 以及配套论文 [Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$（arXiv:2505.23819）](https://arxiv.org/abs/2505.23819)。

上述两个等价布局所对应的线性布局表示为：

```python
gl.DistributedLinearLayout(
    reg_bases=[],
    lane_bases=[[1], [2], [4], [8], [16]],
    warp_bases=[[32], [64]],
    block_bases=[],
    shape=[128],
)
```

可以看出，该线性布局本质上是作用在一维张量索引比特位上的一个 **$7 \times 7$ 单位矩阵**：索引的低 5 位（$2^0 \dots 2^4 = 1, 2, 4, 8, 16$）直接映射为 `lane` 编号，高 2 位（$2^5, 2^6 = 32, 64$）直接映射为 `warp` 编号。

线性布局极为强大，它可以与高维张量（如 5D 或 7D 张量）及 `reshape` 变换协同使用，在保持全局内存合并加载的同时，在内核内部实现零拷贝的复杂数据重排。

---

## 六、本教程核心要点（Main Takeaways）与后续布局速查

本教程的核心总结如下：

1. **显式布局管理**：Gluon 要求显式管理张量布局，并提供了多种面向不同硬件操作与内存层级的布局类型。
2. **决定性的性能影响**：布局对内核性能的影响极为显著（有时可达数倍乃至数量级差距），它直接左右全局内存合并效率、SASS 屏障重叠度、共享内存 Bank Conflict 以及跨线程/跨 Warp 通信开销。
3. **灵活且高性能的抽象武器**：深入掌握布局体系（包括底层的线性布局模型），是编写兼具灵活性与极致硬件利用率 GPU 内核的关键基石。

> **延伸索引（后续 Gluon 教程中的专用布局衔接）**：本篇重点实战了 `BlockedLayout`、`SliceLayout`、`gl.convert_layout` 与 `DistributedLinearLayout`；在后续教程（Gluon 03–06）中，你还将结合异步拷贝与 Tensor Core 进一步使用以下硬件专用布局（详见本节[交互精学版](../guide/gluon-02-layouts/)的数学推导）：
> - **`SwizzledSharedLayout(vec, per_phase, max_phase, order)`**（Gluon 03 `cp.async`）：通过行号异或（XOR）扰动消除共享内存 32-Bank Conflict。
> - **`NVMMASharedLayout(swizzle_byte_width, element_bitwidth, rank)`**（Gluon 04 TMA / Gluon 05 WGMMA / Gluon 06 `tcgen05`）：匹配 Hopper/Blackwell 硬件 TMA 描述符与张量核 32B/64B/128B 交错共享内存格式。
> - **`DotOperandLayout` & `NVMMADistributedLayout`**（Gluon 05 WGMMA）：描述 Tensor Core 矩阵乘输入操作数片段（Operand Fragment）与累加器在寄存器堆中的精确分布。
