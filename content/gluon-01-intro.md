本教程介绍 **Gluon**——一种与 Triton 共享同一套编译基础设施、但面向更低抽象层级的 GPU 编程语言。通过本节，你将理解 Gluon 与 Triton 在设计哲学与抽象边界上的本质差异，并掌握如何编写、启动、测试、自动调优（Autotune）以及性能基准测试（Benchmark）一个完整的 Gluon GPU 内核。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/01-intro.py`，完整保留全部 178 行可运行 Python/Gluon 代码，并对所有文档字符串、正文说明、内联注释与实测基准数据进行逐段中文精译与结构化整理。

---

## Gluon 简介与设计哲学（Triton vs. Gluon）

Gluon 是一种基于与 Triton 相同编译器栈（Compiler Stack）构建的 GPU 编程语言。但与 Triton 不同的是，Gluon 是一种更低层级的语言，在实现 GPU 内核时赋予开发者更多的**控制权（Control）**与相应的**工程责任（Responsibility）**。

本系列教程将系统覆盖使用 Gluon 开发 GPU 内核的完整路径——从最基础的语法与执行模型出发，逐步深入高级优化技术与现代 GPU 硬件特性，最终构建出一个高性能的通用矩阵乘法（GEMM）内核。阅读本系列前，假设你已具备基本的 Triton 使用经验。

### 高层共性

在高层架构上，Gluon 与 Triton 具有诸多共同点：

1. **基于分块的 SPMD 编程模型（Tile-based SPMD）**：二者均实现以分块（Tile）为核心的单程序多数据（SPMD）编程范式。在该模型下，Tile 表示分布于单个“程序实例（Program）”之上的 $N$ 维数组。
2. **共享前端与 JIT 基础设施**：二者均为嵌入在 Python 中的领域特定语言（Python DSL），共享同一套前端解析与即时编译（JIT）基础设施。

### 核心差异：隐式抽象 vs. 显式控制

Triton 对用户屏蔽了内核实现与 GPU 硬件的大量底层细节，将这些关键决策交由编译器自动管理：

- **张量分块布局（Tile Layouts）**
- **片上内存分配（Memory Allocation）**
- **数据搬运路径（Data Movement）**
- **异步执行与同步编排（Asynchrony）**

把上述每一个底层细节都做到极致，对于榨干 GPU 内核性能至关重要。尽管 Triton 编译器能够在极为广泛的内核类型上自动生成高效代码，但在极端性能场景下，它仍然可能落后于手工精调的底层代码。一旦出现性能落差，由于所有底层细节都被隐藏在编译器黑盒之后，Triton 用户几乎无从下手去显著提升性能。

在 **Gluon** 中，这些底层细节被直接暴露给开发者。这意味着编写 Gluon 内核需要更深入地理解 GPU 硬件架构以及 GPU 并行编程的各个维度；但作为回报，开发者能够通过对底层布局、存储与异步指令的精细控制，编写出远超编译器自动推理上限的高性能内核。

---

## 定义第一个 Gluon 内核与宿主机启动器

我们使用 `@gluon.jit` 装饰器来声明一个 Gluon 设备端内核，它从 Python 宿主机侧的调用接口与 Triton 内核完全一致。首先导入所需的依赖模块与 Gluon 语言命名空间 `gl`：

```python
import pytest
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
```

### 标量拷贝内核（`copy_scalar_kernel`）

我们通过一个最简单的“拷贝单个标量”内核来演示 Gluon 内核的定义与调用方式：

```python
@gluon.jit
def copy_scalar_kernel(in_ptr, out_ptr):
    value = gl.load(in_ptr)
    gl.store(out_ptr, value)
```

宿主机侧（Host-side）的启动器（Launcher）负责调用该设备端内核。与 Triton 一样，当把 PyTorch 张量传递给 Gluon 内核时，它们会被隐式转换为指向全局显存首地址的指针；启动网格（Grid）的指定方式也与 Triton 完全相同：

```python
def copy_scalar(input, output):
    # Launch a single program.
    grid = (1, )
    copy_scalar_kernel[grid](input, output, num_warps=1)
```

- `grid = (1, )`：启动单个程序实例（Program / Thread Block）。
- `num_warps=1`：指定每个程序实例仅使用 1 个 Warp（在 NVIDIA GPU 上为 32 个线程）。
- `gl.load(in_ptr)` / `gl.store(out_ptr, value)`：从全局内存指针读取标量值并将其写回目标全局内存地址。

### 单元测试验证（`test_copy_scalar`）

下面为该标量拷贝内核编写单元测试。你可以在终端中执行 `pytest 01-intro.py` 来运行本文件中的所有测试：

```python
def test_copy_scalar():
    input = torch.tensor([42.0], device="cuda")
    output = torch.empty_like(input)
    copy_scalar(input, output)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

---

## 带编译期超参数的 1D 分块拷贝内核（`memcpy_kernel`）

与 Triton 几乎完全相同，我们也可以通过 `gl.constexpr` 将超参数作为编译期常量传递给 Gluon 内核。下面实现一个朴素的内存拷贝（`memcpy`）内核：它将一维张量切分为若干 1D 子分块（Subtiles），每个程序实例负责处理其中一个分块。

```python
@gluon.jit
def memcpy_kernel(in_ptr, out_ptr, xnumel, XBLOCK: gl.constexpr):
    # Each program processes the addresses [pid, pid + BLOCK_X), clamped into
    # the range [0, xnumel).
    pid = gl.program_id(0)
    start = pid * XBLOCK
    end = min(start + XBLOCK, xnumel)
    for i in range(start, end):
        value = gl.load(in_ptr + i)
        gl.store(out_ptr + i, value)


def memcpy(input, output, XBLOCK):
    xnumel = input.numel()
    grid = (triton.cdiv(xnumel, XBLOCK), )
    memcpy_kernel[grid](input, output, xnumel, XBLOCK, num_warps=1)


@pytest.mark.parametrize("XBLOCK", [64])
@pytest.mark.parametrize("xnumel", [40, 500])
def test_memcpy(XBLOCK, xnumel):
    torch.manual_seed(0)
    input = torch.randn(xnumel, device="cuda")
    output = torch.empty_like(input)
    memcpy(input, output, XBLOCK)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

### 源码注释与逻辑精译

| 代码片段 | 中文精译与语义解析 |
| :--- | :--- |
| `XBLOCK: gl.constexpr` | 编译期常量超参数，表示单个程序实例（Program）负责处理的一维元素块长度。 |
| `pid = gl.program_id(0)` | 获取当前程序实例在一维启动网格第 `0` 维上的编号。 |
| `start = pid * XBLOCK`<br>`end = min(start + XBLOCK, xnumel)` | 每个程序实例处理地址区间 $[\text{pid} \cdot \text{XBLOCK},\; \text{pid} \cdot \text{XBLOCK} + \text{XBLOCK})$，并将其截断（Clamp）到合法范围 $[0, \text{xnumel})$ 内（注：上游源码注释笔误写作 `[pid, pid + BLOCK_X)`，实际代码按 `pid * XBLOCK` 偏移计算）。 |
| `for i in range(start, end):`<br>`    value = gl.load(in_ptr + i)`<br>`    gl.store(out_ptr + i, value)` | 在当前程序实例内部使用标量 `for` 循环逐元素加载与写回。每次迭代仅搬运 1 个标量元素。 |
| `grid = (triton.cdiv(xnumel, XBLOCK), )` | 按向上取整除法 $\lceil \text{xnumel} / \text{XBLOCK} \rceil$ 确定一维网格规模，并设置 `num_warps=1` 启动内核。 |
| `@pytest.mark.parametrize(...)` | 使用 `XBLOCK=64`，分别在不能整除分块长度的边界规模 `xnumel=40`（小于单块）与 `xnumel=500`（跨多块且含尾部余数）下验证与原始输入逐比特精确相等（`atol=0, rtol=0`）。 |

---

## 超参数自动调优（Autotune）与带宽基准测试

Gluon 的内核超参数同样可以像 Triton 一样使用 `@triton.autotune` 进行自动调优。下面以自动搜索最优 `XBLOCK` 为例，在 $2^8 = 256$ 至 $2^{13} = 8192$ 之间遍历候选分块大小：

```python
@triton.autotune(
    configs=[triton.Config({"XBLOCK": 2**i}, num_warps=1) for i in range(8, 14)],
    key=["xnumel"],
)
@gluon.jit
def memcpy_kernel_autotune(in_ptr, out_ptr, xnumel, XBLOCK: gl.constexpr):
    memcpy_kernel(in_ptr, out_ptr, xnumel, XBLOCK)


def memcpy_autotune(input, output):
    xnumel = input.numel()

    def grid(META):
        return (triton.cdiv(xnumel, META["XBLOCK"]), )

    memcpy_kernel_autotune[grid](input, output, xnumel)
```

注意上述写法的两个工程细节：

1. **装饰器复用与内核调用**：`@gluon.jit` 标记的 `memcpy_kernel_autotune` 可以直接内联调用另一个 `@gluon.jit` 设备函数 `memcpy_kernel`，并在外层叠加 `@triton.autotune`。
2. **动态网格回调函数**：由于 `XBLOCK` 直到自动调优选择配置时才确定，因此 `grid(META)` 接收包含调优元参数的字典 `META`，动态返回 `(triton.cdiv(xnumel, META["XBLOCK"]), )`。

### 运行基准测试与 GB200 实测数据

你可以通过环境变量 `TRITON_PRINT_AUTOTUNING=1 python 01-intro.py` 运行基准测试脚本，以查看自动调优最终选中了哪一个 `XBLOCK`。

在 **NVIDIA GB200** 上，自动调优选出的最优配置为 `XBLOCK = 2048`。在该配置下拷贝 8 GB 张量（读 8 GiB + 写 8 GiB，共 16 GiB 显存读写流量）的实测性能仅约为 **666 GB/s**，远远低于 GB200 GPU 高达 **8 TB/s** 的峰值显存带宽：

```text
Time:        24.00 ms
Throughput: 666.24 GB/s
```

对应的基准测试主程序代码如下（完整保留官方原文）：

```python
if __name__ == "__main__":
    torch.manual_seed(0)
    xnumel = 2 << 30
    input = torch.randn(xnumel, device="cuda")
    output = torch.empty_like(input)

    fn = lambda: memcpy_autotune(input, output)
    ms = triton.testing.do_bench(fn)
    gbytes = 2 * xnumel * input.element_size() >> 30
    print("Benchmarking memcpy")
    print("===================")
    print(f"Time:        {ms:.2f} ms")
    print(f"Throughput: {gbytes / (ms * 1e-3):.2f} GB/s")
```

- `xnumel = 2 << 30`：即 $2^{31} \approx 2.147 \times 10^9$ 个 `float32` 元素，单个张量占 $2^{31} \times 4\text{ B} = 8\text{ GiB}$ 显存。
- `gbytes = 2 * xnumel * input.element_size() >> 30`：一次 `memcpy` 包含完整读取 `input` 与完整写入 `output`，因此有效总访存量为 $2 \times 8\text{ GiB} = 16\text{ GiB}$。当耗时为 `24.00 ms` 时，吞吐量约为 $16 / 0.024 \approx 666.24\text{ GB/s}$。

---

## 性能瓶颈反思与向显式布局（Tile Layout）演进

既然追求极致性能是使用 Gluon 编写内核的核心动机，我们就必须深入剖析为何上述 `memcpy_autotune` 仅跑出峰值带宽的约 $8.3\%$：

1. **未充分利用 GPU 的线程块内并行度**：每一个 Gluon“程序实例（Program）”对应 GPU 上的一个线程块（Thread Block / CTA）。虽然 GPU 能够同时调度执行大量 CTA，但在我们当前的标量循环内核中，**每个 CTA 每次循环仅拷贝 1 个标量元素**，线程块内部的海量线程资源与向量化访存通道处于严重闲置状态。
2. **迈向分块（Tile）读写与显式布局**：为了在单次操作中并发拷贝大量元素，我们必须加载和存储整个**分块（Tile）**而非逐个标量。然而在 Gluon 中，一旦构造分布式张量分块（例如使用 `gl.arange(start, end, layout=...)` 生成偏移索引并执行分块级 `gl.load`/`gl.store`），就必须显式指定其**张量布局（Layout，如最常用的 `gl.BlockedLayout`）**，并深刻理解不同布局如何决定合并访存（Coalescing）与寄存器占用、进而直接左右内核性能。

在下一篇教程（`02-layouts.py`）中，我们将系统讲解 Gluon 的布局基础及其对内存带宽和指令生成的影响。

### 本节核心要点（Takeaways）

1. **高层体验一致**：编写 Gluon 内核的高层概念与工作流（装饰器、测试、Autotune、Benchmark）与编写 Triton 内核基本一致。
2. **熟悉的 SPMD 范式**：Gluon 同样实现了基于分块的 SPMD 编程模型，有 Triton 经验的开发者可以平滑过渡。
3. **变更聚焦于设备端代码**：Gluon 主要改变的是设备端（Device Code）的编写方式；对于宿主机侧（Host-side）代码而言，唯一的变化通常仅在于 Gluon 内核可能会暴露出更多的可调超参数。
