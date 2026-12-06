在本教程中，你将使用 Triton 编写一个简单的向量加法（Vector Addition）内核。通过这一入门实践，你将系统掌握以下核心内容：

- Triton 的基础编程模型（基于分块的 SPMD 执行范式）；
- 用于定义 Triton GPU 内核的 `triton.jit` 装饰器；
- 将自定义算子与原生参考实现（PyTorch）进行数值正确性验证及性能基准测试（Benchmark）的最佳实践。

> 本页严格忠实于官方上游源码 `upstream/tutorials/01-vector-add.py`，完整保留全部可运行代码，并对所有文档字符串、正文说明与源码注释进行逐段中文精译与结构化整理。

---

## 计算内核（Compute Kernel）

我们首先导入 PyTorch 与 Triton 模块，并通过 Triton 运行时驱动接口获取当前激活的 PyTorch 设备句柄，随后使用 `@triton.jit` 装饰器定义向量加法内核 `add_kernel`。

```python
import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def add_kernel(x_ptr,  # *Pointer* to first input vector.
               y_ptr,  # *Pointer* to second input vector.
               output_ptr,  # *Pointer* to output vector.
               n_elements,  # Size of the vector.
               BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
               # NOTE: `constexpr` so it can be used as a shape value.
               ):
    # There are multiple 'programs' processing different data. We identify which program
    # we are here:
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    # This program will process inputs that are offset from the initial data.
    # For instance, if you had a vector of length 256 and block_size of 64, the programs
    # would each access the elements [0:64, 64:128, 128:192, 192:256].
    # Note that offsets is a list of pointers:
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Create a mask to guard memory operations against out-of-bounds accesses.
    mask = offsets < n_elements
    # Load x and y from DRAM, masking out any extra elements in case the input is not a
    # multiple of the block size.
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    # Write x + y back to DRAM.
    tl.store(output_ptr + offsets, output, mask=mask)
```

### 内核参数与逐行注释精译

| 代码符号 / 语句 | 原文注释中文精译与语义说明 |
| :--- | :--- |
| `DEVICE = triton.runtime.driver.active.get_active_torch_device()` | 获取当前激活的 Triton 运行时后端对应的 PyTorch 设备对象（如 `cuda:0` 等），保证脚本在不同加速器后端下的可移植性。 |
| `x_ptr` | 指向第一个输入向量的**指针（Pointer）**。 |
| `y_ptr` | 指向第二个输入向量的**指针（Pointer）**。 |
| `output_ptr` | 指向输出向量的**指针（Pointer）**。 |
| `n_elements` | 向量包含的元素总个数（向量长度）。 |
| `BLOCK_SIZE: tl.constexpr` | 每个程序实例（Program）负责处理的元素数量。**注意**：必须标记为 `tl.constexpr`（编译期常量），以便将其用作张量/分块的形状（Shape）值。 |
| `pid = tl.program_id(axis=0)` | 并发执行时存在多个“程序实例（Program）”分别处理不同的数据分片，此处用于识别当前正在执行的是哪一个程序实例。由于采用一维（1D）启动网格，因此 `axis=0`。 |
| `block_start = pid * BLOCK_SIZE`<br>`offsets = block_start + tl.arange(0, BLOCK_SIZE)` | 当前程序实例将处理相对于数据起始地址存在偏移的输入片段。例如，若向量长度为 `256`、`BLOCK_SIZE` 为 `64`，则 4 个程序实例分别访问 `[0:64]`、`[64:128]`、`[128:192]`、`[192:256]` 区间。注意 `offsets` 表示一组（一维向量形式的）偏移索引，与基指针相加后形成一组指针。 |
| `mask = offsets < n_elements` | 创建布尔掩码（Mask），用于保护内存读写操作，防止越界访存（Out-of-Bounds Access）。 |
| `x = tl.load(x_ptr + offsets, mask=mask)`<br>`y = tl.load(y_ptr + offsets, mask=mask)` | 从设备显存（DRAM）加载 `x` 与 `y`，当输入向量长度不是 `BLOCK_SIZE` 的整数倍时，通过 `mask` 屏蔽掉超出边界的多余元素。 |
| `output = x + y` | 在片上寄存器中对加载的向量分块执行逐元素加法。 |
| `tl.store(output_ptr + offsets, output, mask=mask)` | 将计算结果 `x + y` 按掩码保护写回设备显存（DRAM）。 |

---

## 宿主机封装函数与网格启动（Helper Function & Launch Grid）

接下来，我们声明一个辅助封装函数 `add`，用于完成两项工作：（1）预先分配输出张量 `output`（即数学意义上的结果向量 $z$）；（2）根据张量规模计算合适的网格（Grid）与分块（Block）尺寸，并将上述内核加入设备执行队列。

```python
def add(x: torch.Tensor, y: torch.Tensor):
    # We need to preallocate the output.
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE
    n_elements = output.numel()
    # The SPMD launch grid denotes the number of kernel instances that run in parallel.
    # It is analogous to CUDA launch grids. It can be either Tuple[int], or Callable(metaparameters) -> Tuple[int].
    # In this case, we use a 1D grid where the size is the number of blocks:
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    # NOTE:
    #  - Each torch.tensor object is implicitly converted into a pointer to its first element.
    #  - `triton.jit`'ed functions can be indexed with a launch grid to obtain a callable GPU kernel.
    #  - Don't forget to pass meta-parameters as keywords arguments.
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    # We return a handle to z but, since `torch.cuda.synchronize()` hasn't been called, the kernel is still
    # running asynchronously at this point.
    return output
```

### 封装函数关键注释精译

1. **输出预分配与设备一致性校验**：必须先通过 `torch.empty_like(x)` 预分配输出张量内存，并断言 `x`、`y` 与 `output` 均位于 `DEVICE` 上。
2. **SPMD 启动网格（Launch Grid）**：SPMD（Single Program, Multiple Data）启动网格指定了并行运行的内核实例数量，类比于 CUDA 的启动网格（Launch Grid）。它可以是一个整数元组 `Tuple[int]`，也可以是一个以元参数字典为输入的函数 `Callable(metaparameters) -> Tuple[int]`。本例采用一维网格，网格大小等于总分块数：
   $$\text{grid}_0 = \texttt{triton.cdiv(n\_elements, meta['BLOCK\_SIZE'])} = \left\lceil \frac{n_{\text{elements}}}{\text{BLOCK\_SIZE}} \right\rceil$$
3. **三条官方注意事项（NOTE）**：
   - 每个 `torch.Tensor` 对象在传入 Triton 内核时，都会被**隐式转换**为指向其首元素的设备指针；
   - 经 `triton.jit` 装饰的函数可通过启动网格下标索引（`add_kernel[grid]`）得到可直接调用的 GPU 内核对象；
   - 切勿忘记将元参数（Meta-parameters，如 `BLOCK_SIZE=1024`）以**关键字参数**形式传入。
4. **异步执行语义**：函数直接返回结果张量 `output`（即 $z$）的句柄；由于尚未调用 `torch.cuda.synchronize()`，此时 GPU 内核仍在设备流（Stream）上**异步执行**。

---

## 数值正确性验证（Correctness Test）

现在，我们可以调用上述 `add` 函数计算两个 `torch.Tensor` 对象的逐元素之和，并与 PyTorch 原生加法 `x + y` 对比以验证正确性：

```python
torch.manual_seed(0)
size = 98432
x = torch.rand(size, device=DEVICE)
y = torch.rand(size, device=DEVICE)
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')
```

运行上述测试后，PyTorch 与 Triton 的输出完全一致（最大绝对误差 `torch.max(torch.abs(output_torch - output_triton))` 为 `0.0`），说明我们的内核逻辑已准备就绪（*Seems like we're good to go!*）。

---

## 性能基准测试（Benchmark）

完成正确性验证后，我们可以在不同长度的向量上对自定义算子进行性能基准测试，以评估其相对于 PyTorch 原生实现的表现。为了简化多规模压测与可视化流程，Triton 内置了 `triton.testing` 工具集，可帮助我们简洁地绘制自定义算子在不同问题规模下的性能曲线。

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # Argument names to use as an x-axis for the plot.
        x_vals=[2**i for i in range(12, 28, 1)],  # Different possible values for `x_name`.
        x_log=True,  # x axis is logarithmic.
        line_arg='provider',  # Argument name whose value corresponds to a different line in the plot.
        line_vals=['triton', 'torch'],  # Possible values for `line_arg`.
        line_names=['Triton', 'Torch'],  # Label name for the lines.
        styles=[('blue', '-'), ('green', '-')],  # Line styles.
        ylabel='GB/s',  # Label name for the y-axis.
        plot_name='vector-add-performance',  # Name for the plot. Used also as a file name for saving the plot.
        args={},  # Values for function arguments not in `x_names` and `y_name`.
    ))
def benchmark(size, provider):
    x = torch.rand(size, device=DEVICE, dtype=torch.float32)
    y = torch.rand(size, device=DEVICE, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
    gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)
```

### 基准测试配置项与指标计算说明

- **`x_names=['size']` / `x_vals=[2**i for i in range(12, 28, 1)]` / `x_log=True`**：以向量长度 `size` 作为横轴，取值从 $2^{12} = 4{,}096$ 到 $2^{27} = 134{,}217{,}728$（共 16 个对数等距采样点），横轴采用对数坐标。
- **`line_arg='provider'` / `line_vals=['triton', 'torch']` / `line_names=['Triton', 'Torch']`**：以实现提供方 `provider` 区分不同曲线，分别对应蓝色实线（Triton）与绿色实线（Torch）。
- **`ylabel='GB/s'` / `plot_name='vector-add-performance'`**：纵轴指标为有效显存带宽（GB/s），图像名称同时用作结果保存的文件名。
- **`args={}`**：用于指定既不在 `x_names` 也不在 `line_arg` 中的固定函数参数（本例为空）。
- **`triton.testing.do_bench(..., quantiles=[0.5, 0.2, 0.8])`**：自动完成设备预热（Warmup）、重复计时与分位数统计，返回中位数耗时 `ms`、20% 分位耗时 `min_ms` 以及 80% 分位耗时 `max_ms`（单位：毫秒）。
- **有效显存带宽换算**：向量加法每计算一个元素需要读取 `x`、读取 `y` 并写回 `output`（共 3 次张量访问），因此总数据搬运字节数为 $3 \times N \times \text{element\_size}$，对应十进制带宽公式为：
  $$\text{GB/s} = \frac{3 \times \texttt{x.numel()} \times \texttt{x.element\_size()} \times 10^{-9}}{\texttt{ms} \times 10^{-3}}$$
  由于带宽与耗时成反比，返回值顺序为 `(gbps(ms), gbps(max_ms), gbps(min_ms))`，分别对应中位数带宽、带宽下界（对应 80% 分位高耗时 `max_ms`）与带宽上界（对应 20% 分位低耗时 `min_ms`）。

---

## 运行测试与官方性能结果

现在即可运行上述被 `@triton.testing.perf_report` 装饰的 `benchmark` 函数。传入 `print_data=True` 可在终端打印各规模下的性能数据表，传入 `show_plots=True` 可直接绘制性能曲线；如需将图像与原始 CSV 数据保存到磁盘，还可额外指定 `save_path='/path/to/results/'`：

```python
benchmark.run(print_data=True, show_plots=True)
```

![Triton 与 PyTorch 向量加法在不同规模下的有效显存带宽对比（GB/s），横轴为对数坐标向量长度 size（2^12 至 2^27），蓝线为 Triton、绿线为 Torch，阴影带表示 20%–80% 分位区间](/assets/images/sphx_glr_01-vector-add_001.png)

从官方基准曲线可以看到：

- 在中小规模（$4{,}096 \le \text{size} \le 10^5$）区间，由于内核启动固定开销与并发块数不足以填满 GPU 所有 SM，实测有效带宽处于 $10\text{–}200\text{ GB/s}$ 爬坡阶段；
- 随着向量规模增大至 $10^6\text{–}10^7$，有效带宽迅速攀升至 $800\text{–}1{,}450\text{ GB/s}$；
- 当向量长度达到 $2^{25}\text{–}2^{27}$（约 $3.35 \times 10^7$ 至 $1.34 \times 10^8$ 个 FP32 元素，单张量约 $128\text{–}512\text{ MB}$）时，吞吐趋于饱和并逼近 $1{,}680\text{ GB/s}$ 以上（接近测试 GPU 的 HBM 显存带宽极限），且 **Triton 内核的曲线与 PyTorch 高度重合**，以极简的 Python 块级代码达到了与高度优化的原生 CUDA 算子相当的硬件带宽利用率。
