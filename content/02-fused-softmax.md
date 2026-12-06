在本教程中，你将编写一个**融合 Softmax（Fused Softmax）**算子；对于一类特定矩阵——**单行数据可以完整放入 GPU 片上 SRAM（共享内存与寄存器堆）的矩阵**——该算子的运行速度将显著超越 PyTorch 原生实现。

通过本教程，你将掌握以下核心内容：

- **内核融合（Kernel Fusion）**对显存带宽受限（Bandwidth-Bound）算子带来的性能收益。
- Triton 中的**归约算子（Reduction Operators）**（如 `tl.max` 与 `tl.sum`）的用法与掩码边界处理。

## 动机（Motivations）

为逐元素加法（Elementwise Addition）编写自定义 GPU 内核具有很好的教学价值，但在实际工程中能带来的提升十分有限。因此，我们转而考察一个更贴近实际深度学习负载的场景——简单的（数值稳定版）Softmax 运算：

```python
import torch

import triton
import triton.language as tl
from triton.runtime import driver

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cdna():
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in ('gfx940', 'gfx941', 'gfx942',
                                                                                   'gfx90a')


def naive_softmax(x):
    """Compute row-wise softmax of X using native pytorch

    We subtract the maximum element in order to avoid overflows. Softmax is invariant to
    this shift.
    """
    # read  MN elements ; write M  elements
    x_max = x.max(dim=1)[0]
    # read MN + M elements ; write MN elements
    z = x - x_max[:, None]
    # read  MN elements ; write MN elements
    numerator = torch.exp(z)
    # read  MN elements ; write M  elements
    denominator = numerator.sum(dim=1)
    # read MN + M elements ; write MN elements
    ret = numerator / denominator[:, None]
    # in total: read 5MN + 2M elements ; wrote 3MN + 2M elements
    return ret
```

当使用 PyTorch 朴素实现计算 `y = naive_softmax(x)`（其中 $x \in \mathbb{R}^{M \times N}$）时，需要从 DRAM 中读取 $5MN + 2M$ 个元素，并写回 $3MN + 2M$ 个元素。这种访存模式显然极为浪费；我们更希望拥有一个自定义的**“融合（Fused）”内核**：它只需从 DRAM 读取一次 $X$，并在片上（On-Chip）完成全部必要计算。

这样做仅需读取和写回 $MN$ 个元素<d-footnote>官方源码英文注释此处写作 “only $MN$ bytes”，结合紧随其后的加速比公式 $(8MN + 4M) / 2MN$ 可知，其真实含义为各读写一次 $MN$ 个元素（合计 $2MN$ 个元素，若每个元素占 $b$ 字节则读写总量比例不变）。</d-footnote>，因此理论上可获得约 $4\times$ 的加速比，即：

$$\frac{8MN + 4M}{2MN} \approx 4$$

`torch.jit.script` 标志旨在自动执行此类“内核融合”，但正如我们稍后将在基准测试中看到的，其实际表现仍远非理想。

## 计算内核（Compute Kernel）

我们的 Softmax 内核采用如下工作方式：每个 Program（程序实例）按“总 Program 数”为步长，跨行加载输入矩阵 $X$ 中的一组行，在片上完成归一化计算，然后将结果写回输出矩阵 $Y$。

需要注意的是，Triton 存在一项重要约束：**每个数据块（Block）所包含的元素数量必须是 2 的幂（Power of Two）**。因此，若要支持任意形状的输入张量，我们必须在内核内部对每一行进行隐式“填充（Pad）”，并通过掩码（Mask）妥善保护所有访存操作：

```python
@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    # starting row of the program
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # The stride represents how much we need to increase the pointer to advance 1 row
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # The block size is the next power of two greater than n_cols, so we can fit each
        # row in a single block
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # Load the row into SRAM, using a mask since BLOCK_SIZE may be > than n_cols
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # Subtract maximum for numerical stability
        row_minus_max = row - tl.max(row, axis=0)
        # Note that exponentiation in Triton is fast but approximate (i.e., think __expf in CUDA)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # Write back output to DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)
```

上述内核代码中的关键注释要点如下：

- **步长与行指针**：`row_start = tl.program_id(0)` 决定当前 Program 的起始行号，`row_step = tl.num_programs(0)` 决定跨行步长；`input_row_stride` 表示指针向前移动一行所需的偏移量。
- **块大小与越界掩码**：`BLOCK_SIZE` 取大于等于 `n_cols` 的最小 2 的幂，以便单行完整装入一个块；由于 `BLOCK_SIZE` 可能大于 `n_cols`，使用 `mask = col_offsets < n_cols` 进行边界保护，并将越界槽位填充为 `other=-float('inf')`（使越界值既不影响 `tl.max`，经 `tl.exp` 后又恰好变为 $0$，不影响 `tl.sum`）。
- **数值稳定与快速指数**：减去行最大值 `tl.max(row, axis=0)` 以确保数值稳定；Triton 中的 `tl.exp` 是快速近似实现（可类比 CUDA 中的 `__expf`）。

接下来，我们可以创建一个辅助函数，用于为任意输入张量完成内核的入队调度及其元参数（Meta-Arguments）配置：

```python
properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]
NUM_REGS = properties["max_num_regs"]
SIZE_SMEM = properties["max_shared_mem"]
WARP_SIZE = properties["warpSize"]
target = triton.runtime.driver.active.get_current_target()
kernels = {}


def softmax(x):
    n_rows, n_cols = x.shape

    # The block size of each loop iteration is the smallest power of two greater than the number of columns in `x`
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Another trick we can use is to ask the compiler to use more threads per row by
    # increasing the number of warps (`num_warps`) over which each row is distributed.
    # You will see in the next tutorial how to auto-tune this value in a more natural
    # way so you don't have to come up with manual heuristics yourself.
    num_warps = 8

    # Number of software pipelining stages.
    num_stages = 4 if SIZE_SMEM > 200000 else 2

    # Allocate output
    y = torch.empty_like(x)

    # pre-compile kernel to get register usage and compute thread occupancy.
    kernel = softmax_kernel.warmup(y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE,
                                   num_stages=num_stages, num_warps=num_warps, grid=(1, ))
    kernel._init_handles()
    n_regs = kernel.n_regs
    size_smem = kernel.metadata.shared
    if is_hip():
        # NUM_REGS represents the number of regular purpose registers. On CDNA architectures this is half of all registers available.
        # However, this is not always the case. In most cases all registers can be used as regular purpose registers.
        # ISA SECTION (3.6.4 for CDNA3)
        # VGPRs are allocated out of two pools: regular VGPRs and accumulation VGPRs. Accumulation VGPRs are used
        # with matrix VALU instructions, and can also be loaded directly from memory. A wave may have up to 512 total
        # VGPRs, 256 of each type. When a wave has fewer than 512 total VGPRs, the number of each type is flexible - it is
        # not required to be equal numbers of both types.
        NUM_GPRS = NUM_REGS
        if is_cdna():
            NUM_GPRS = NUM_REGS * 2

        # MAX_NUM_THREADS represents maximum number of resident threads per multi-processor.
        # When we divide this number with WARP_SIZE we get maximum number of waves that can
        # execute on a CU (multi-processor)  in parallel.
        MAX_NUM_THREADS = properties["max_threads_per_sm"]
        max_num_waves = MAX_NUM_THREADS // WARP_SIZE
        occupancy = min(NUM_GPRS // WARP_SIZE // n_regs, max_num_waves) // num_warps
    else:
        occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)
    occupancy = min(occupancy, SIZE_SMEM // size_smem)
    num_programs = NUM_SM * occupancy

    num_programs = min(num_programs, n_rows)

    # Create a number of persistent programs.
    kernel[(num_programs, 1, 1)](y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE, num_stages)
    return y
```

辅助函数 `softmax(x)` 中的关键工程配置说明如下：

- **单行块大小与线程数**：`BLOCK_SIZE = triton.next_power_of_2(n_cols)` 取大于等于列数的最小 2 的幂；同时我们可以通过增大 `num_warps`（此处设为 `8`）来指示编译器为每一行分配更多线程并行处理（在下一篇教程中，我们将学习如何通过自动调优更自然地选择该参数，而非手动硬编码启发式值）。
- **软件流水线级数**：根据单 SM 共享内存容量设置 `num_stages = 4 if SIZE_SMEM > 200000 else 2`。
- **预编译与硬件占用率（Occupancy）估算**：调用 `softmax_kernel.warmup(..., grid=(1,))` 与 `kernel._init_handles()` 预编译内核，读取每个线程的寄存器消耗 `n_regs = kernel.n_regs` 以及每个程序块的共享内存消耗 `size_smem = kernel.metadata.shared`。
  - **AMD HIP / CDNA 后端说明**：`NUM_REGS` 表示通用向量寄存器（Regular Purpose Registers）数量。在 CDNA 架构（`gfx90a` / `gfx940` / `gfx941` / `gfx942`）上，依据 CDNA3 ISA 第 3.6.4 节，VGPR 分为常规 VGPR 与累加 VGPR 两个池（每个 Wave 最多 512 个 VGPR，两类各 256 个；当少于 512 个时两类配比灵活分配），因此在大多数情况下全部寄存器均可作为通用寄存器使用，故 `NUM_GPRS = NUM_REGS * 2`。再用每 CU 最大驻留线程数 `MAX_NUM_THREADS` 除以 `WARP_SIZE` 得到最大并发 Wave 数 `max_num_waves`，结合寄存器上限计算 `occupancy`。
  - **NVIDIA CUDA 后端说明**：直接按 `NUM_REGS // (n_regs * WARP_SIZE * num_warps)` 计算受寄存器约束的占用率。
  - **综合共享内存上限并启动持久程序**：对寄存器占用率与共享内存占用率 `SIZE_SMEM // size_smem` 取最小值，得到单 SM 可同时驻留的 Program 数 `occupancy`，再以 `num_programs = min(NUM_SM * occupancy, n_rows)` 启动一组**持久化 Program（Persistent Programs）**。

## 单元测试（Unit Test）

我们使用一个**行数与列数均非 2 的幂的不规则矩阵**（`1823 × 781`）对内核进行正确性测试，以验证内部的填充（Padding）与掩码机制是否正常工作：

```python
torch.manual_seed(0)
x = torch.randn(1823, 781, device=DEVICE)
y_triton = softmax(x)
y_torch = torch.softmax(x, axis=1)
assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)
```

正如预期，Triton 内核与 PyTorch 原生实现的结果完全一致。

## 性能基准测试（Benchmark）

下面我们在固定输入矩阵为 **4096 行**的前提下，测量算子性能随列数 $N$ 变化的趋势，并将其与以下两个基准进行对比：

1. PyTorch 原生融合算子 `torch.softmax`；
2. 上文定义的朴素实现 `naive_softmax`。

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],  # argument names to use as an x-axis for the plot
        x_vals=[128 * i for i in range(2, 100)],  # different possible values for `x_name`
        line_arg='provider',  # argument name whose value corresponds to a different line in the plot
        line_vals=['triton', 'torch', 'naive_softmax'],  # possible values for `line_arg``
        line_names=["Triton", "Torch", "Naive Softmax"],  # label name for the lines
        styles=[('blue', '-'), ('green', '-'), ('red', '-')],  # line styles
        ylabel="GB/s",  # label name for the y-axis
        plot_name="softmax-performance",  # name for the plot. Used also as a file name for saving the plot.
        args={'M': 4096},  # values for function arguments not in `x_names` and `y_name`
    ))
def benchmark(M, N, provider):
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
    if provider == 'torch':
        ms = triton.testing.do_bench(lambda: torch.softmax(x, axis=-1))
    if provider == 'triton':
        ms = triton.testing.do_bench(lambda: softmax(x))
    if provider == 'naive_softmax':
        ms = triton.testing.do_bench(lambda: naive_softmax(x))
    gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms)


benchmark.run(show_plots=True, print_data=True)
```

运行上述基准测试脚本得到的官方性能对比图如下：

![Triton Fused Softmax（蓝线）、PyTorch 原生 torch.softmax（绿线）与朴素 naive_softmax（红线）在固定行数 M = 4096、列宽 N 为 256 至 12672 区间内的有效显存带宽（GB/s）对比](/assets/images/sphx_glr_02-fused-softmax_001.png)

从上图中可以观察到以下两点结论：

- **Triton 的速度是 Torch JIT<d-footnote>注：官方最新版教程代码中已将基准测试中的对比项从早期的 `@torch.jit.script` 改为直接调用 `naive_softmax`，但文末结论仍保留了 “Torch JIT” 的表述；无论是否开启 TorchScript，未经融合的 5 步拆分实现都会受限于约 $4\times$ 的额外 HBM 流量。</d-footnote>（朴素未融合实现）的 4 倍**：这印证了我们的判断——Torch JIT 在此处并未执行有效的跨算子内核融合。
- **Triton 明显快于 `torch.softmax`（在绝大多数列宽区间内更稳定且领先）——同时代码更加易读、易懂且易于维护**。不过需要注意，PyTorch 内置的 `softmax` 算子更具通用性，能够支持任意维度与任意形状的输入张量（包括单行远超片上 SRAM 容量的情形）。
