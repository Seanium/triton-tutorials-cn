本篇是 Triton 官方教程第 11 篇（`11-programmatic-dependent-launch.py`）的完整中文译注与逐行源码对照版。该教程在经典的向量加法（Vector Add）内核基础上，展示了如何在 NVIDIA Hopper 及 Blackwell（Compute Capability $\ge 9.0$，`sm_90+`）GPU 上使用 **程序化依赖启动（Programmatic Dependent Launch，PDL）** 与底层 **网格依赖控制（Grid Dependency Control，GDC）** 原语实现连续内核之间的硬件级重叠执行。

---

## 1. 概述与官方参考资料

本脚本演示了如何在 Triton 中基于向量加法示例使用程序化依赖启动（Programmatic Dependent Launch，PDL）。

官方底层规范参考：
- **CUDA C++ 编程指南（PDL 与核间同步）**：[Programmatic Dependent Launch and Synchronization](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization)
- **PTX ISA 参考手册（`griddepcontrol` 指令）**：[Parallel Synchronization and Communication Instructions: `griddepcontrol`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol)

运行命令：

```bash
python 11-programmatic-dependent-launch.py
```

---

## 2. 硬件架构检测与环境要求

PDL 是 NVIDIA 从 **Hopper 架构（`sm_90`）** 开始引入并在 **Blackwell 架构（`sm_100+`）** 持续支持的硬件调度特性。因此脚本首先通过 Triton 运行时驱动后端与 PyTorch CUDA 计算能力（Compute Capability）检查当前设备是否支持 PDL：

```python
import torch
import triton
import triton.language as tl


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_pdl():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9
```

- `is_cuda()`：确认当前激活的 Triton 目标后端为 `"cuda"`。
- `supports_pdl()`：确认后端为 CUDA 且 GPU 主计算能力版本号 $\ge 9$（如 H100/H200 的 `9.0`、B200/GB200 的 `10.0` 等）。在 Ampere（`sm_80`）或更早架构上运行时，脚本将打印 `"PDL is not supported on this device"` 并安全退出。

---

## 3. 基于 PDL 的向量加法内核（`add_kernel`）

在支持 PDL 的内核中，Triton 通过 `triton.language.extra.cuda` 模块暴露了两个直接映射到 PTX `griddepcontrol` 指令的设备端原语：

1. **`tl.extra.cuda.gdc_wait()`**：
   - 等待**前序内核（prior kernel）中的所有程序实例（CTA / Program）全部执行完毕**后再继续向下执行。
   - 保证所有在程序序（program order）上位于 `gdc_wait()` 之前的前序内核访存操作都已完成且对当前内核可见——例如，若前序内核向 `x` 或 `y` 写入了新数据，在 `gdc_wait()` 之后读取 `x` 或 `y` 必然能观测到更新后的数值。
2. **`tl.extra.cuda.gdc_launch_dependents()`**：
   - 向 GPU 运行时调度系统发出提示（hint），允许其尽早启动当前内核的后续依赖内核（dependent kernels）。
   - 这些后续依赖内核在启动时也**必须**开启 PDL 标志（`launch_pdl=True`）。
   - 一旦当前内核中的**所有程序实例**都已执行 `gdc_launch_dependents()`（或者已执行完毕退出），且 GPU 上存在足够的空闲硬件资源（SM 寄存器、共享内存、线程块槽位等），后续依赖网格（dependent grid）即可立即开始发射执行。
   - **重要说明**：与 `gdc_wait()` 不同，`gdc_launch_dependents()` 本身**不提供任何额外的内存序（memory-ordering）保证**。

对应内核实现如下：

```python
# 在本示例中演示基于 PDL 的向量加法内核
@triton.jit
def add_kernel(x_ptr,  #
               y_ptr,  #
               output_ptr,  #
               n_elements,  #
               BLOCK_SIZE: tl.constexpr,  #
               USE_GDC: tl.constexpr,  #
               ):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    if USE_GDC:
        # GDC wait 会等待前序内核中的所有程序（CTA）全部完成后再继续执行。
        # 这确保了前序内核在程序序上的所有访存操作都已完成且可见，
        # 例如：若前序内核向 x 或 y 写入了数据，此处之后读取到的必为新值。
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    if USE_GDC:
        # GDC launch dependents 向运行时系统发出提示，允许启动后续依赖内核。
        # 这些依赖内核同样必须在启用 PDL 标志的前提下启动。
        # 一旦所有程序都发出了 GDC launch 提示（或已执行结束），
        # 只要硬件资源充足，依赖网格即可立即开始执行。
        # 注意：与 `gdc_wait` 不同，该指令本身不提供任何额外的内存序保证。
        tl.extra.cuda.gdc_launch_dependents()
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

请注意内核中的执行分段：
- **前导段（Prologue，位于 `gdc_wait()` 之前）**：计算 `pid`、`block_start`、`offsets` 和边界掩码 `mask`。这些地址与掩码计算不依赖前序内核的全局内存输出结果，因此可以在前序内核尚未完全退出时提前执行。
- **同步屏障（`gdc_wait()`）**：紧贴在读取全局输入张量 `x`、`y` 之前，确保数据依赖完全就绪。
- **发射提示（`gdc_launch_dependents()`）**：紧跟在 `tl.load` 之后、算术求和与 `tl.store` 写回之前，允许下一轮内核提前启动并重叠执行其前导段。

---

## 4. 主机端启动封装：编译期开关与运行时 PDL 标志（`add`）

要在 Triton 中完整启用 PDL，必须同时协同配置**两个参数**：
1. **`USE_GDC=launch_pdl`**：内核内部的 `tl.constexpr` 编译期常量，决定 Triton 编译器是否在 PTX 中生成 `griddepcontrol.wait` 与 `griddepcontrol.launch_dependents` 指令。
2. **`launch_pdl=launch_pdl`**：Triton 内核启动器的运行时关键字参数，通知底层 CUDA 驱动在提交内核时附加 `cudaLaunchAttributeProgrammaticStreamSerialization` 启动属性，使硬件调度器允许同流上的后续内核与当前内核重叠启动。

```python
def add(x: torch.Tensor, y: torch.Tensor, launch_pdl: bool = True):
    output = torch.empty_like(x)
    assert x.device == y.device and output.device == x.device
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel[grid](
        x, y, output, n_elements, BLOCK_SIZE=1024,
        USE_GDC=launch_pdl,  # 设置内核中的 constexpr 以启用网格依赖控制（GDC）
        launch_pdl=launch_pdl,  # 在内核启动时开启 PDL 运行时标志
    )
    return output
```

---

## 5. 正确性验证与 CUDA Graph 性能基准测试

### 5.1 正确性验证（`validate`）

`validate(n_elements)` 生成一对 `float32` 随机向量，将启用 PDL 的 Triton `add(x, y)` 结果与 PyTorch 原生 `x + y` 进行比对，并输出校验结果（`✅` 或 `❌`）：

```python
def validate(n_elements):
    x = torch.rand(n_elements, device="cuda", dtype=torch.float32)
    y = torch.rand(n_elements, device="cuda", dtype=torch.float32)

    torch_result = x + y
    add_result = add(x, y)

    torch_vs_add = "✅" if torch.allclose(torch_result, add_result, atol=1.0) else "❌"
    print(f"Number of Elements={n_elements} verification naive vs: ", end="")
    print(f"add: {torch_vs_add}")
```

### 5.2 性能基准测试（`benchmark`）

性能测试覆盖向量长度 $N \in \{2^{23}, 2^{24}, 2^{25}, 2^{26}, 2^{27}\}$（单张量从 $32\text{ MB}$ 到 $512\text{ MB}$），对比启用 PDL（`pdl-fp32`）与关闭 PDL（`fp32`）的等效显存带宽（单位：`GB/s`）：

- 使用 **`triton.testing.do_bench_cudagraph(fn, quantiles=quantiles, rep=100)`**：通过 CUDA Graph 将连续重复的内核启动固化为图节点并在同一流上背靠背回放，消除主机侧 Python/CUDA API 启动开销，从而直接测量 GPU 设备端连续内核之间的调度与重叠收益。
- 等效带宽按向量加法的总显存访问量（读取 `x`、读取 `y`、写回 `output`，共 3 倍张量字节数）计算：

$$\text{Bandwidth (GB/s)} = \frac{3 \times N \times \text{element\_size} \times 10^{-9}}{t_{\text{ms}} \times 10^{-3}}$$

---

## 6. 完整官方源码（`11-programmatic-dependent-launch.py`）

以下为 Triton 上游仓库 `python/tutorials/11-programmatic-dependent-launch.py` 的完整逐字源码：

```python
"""
Programmatic Dependent Launch
=====================
This script demonstrates the use of programmatic dependent launch (PDL) ontop of the vector-add example using Triton.

For CUDA reference on programmatic dependent launch see https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization.
For PTX reference on programmatic dependent launch see https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol.

.. code-block:: bash
    python 11-programmatic-dependent-launch.py
"""

import torch
import triton
import triton.language as tl


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_pdl():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


# In this example
@triton.jit
def add_kernel(x_ptr,  #
               y_ptr,  #
               output_ptr,  #
               n_elements,  #
               BLOCK_SIZE: tl.constexpr,  #
               USE_GDC: tl.constexpr,  #
               ):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    if USE_GDC:
        # GDC wait waits for ALL programs in the the prior kernel to complete before continuing.
        # This ensures any memory operations happen before the wait in program order,
        # e.g. if the prior kernel writes to x or y the new values will be visible.
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    if USE_GDC:
        # GDC launch dependents hints the runtime system to launch dependent kernels.
        # These dependent kernels must also be launched with PDL enabled.
        # Once GDC launch has been issued by ALL programs or
        # programs have finished, the dependent grid can begin if there are enough resources.
        # Note: this by itself provides no additional memory-ordering guarentees, unlike `gdc_wait`
        tl.extra.cuda.gdc_launch_dependents()
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor, launch_pdl: bool = True):
    output = torch.empty_like(x)
    assert x.device == y.device and output.device == x.device
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel[grid](
        x, y, output, n_elements, BLOCK_SIZE=1024,
        USE_GDC=launch_pdl,  # set constexpr in kernel to use grid dependence control
        launch_pdl=launch_pdl,  # launch kernel with PDL flag set enabled
    )
    return output


def validate(n_elements):
    x = torch.rand(n_elements, device="cuda", dtype=torch.float32)
    y = torch.rand(n_elements, device="cuda", dtype=torch.float32)

    torch_result = x + y
    add_result = add(x, y)

    torch_vs_add = "✅" if torch.allclose(torch_result, add_result, atol=1.0) else "❌"
    print(f"Number of Elements={n_elements} verification naive vs: ", end="")
    print(f"add: {torch_vs_add}")


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(23, 28, 1)],
        x_log=False,
        line_arg="provider",
        line_vals=["pdl-fp32", "fp32"],
        line_names=["PDL", "No PDL"],
        styles=[("red", "-"), ("blue", "-")],
        ylabel='GB/s',
        plot_name="pdl-performance",
        args={},
    ))
def benchmark(size, provider):
    x = torch.rand(size, device="cuda", dtype=torch.float32)
    y = torch.rand(size, device="cuda", dtype=torch.float32)

    quantiles = [0.5, 0.2, 0.8]

    fn = lambda: add(x, y, "pdl" in provider)

    ms, min_ms, max_ms = triton.testing.do_bench_cudagraph(fn, quantiles=quantiles, rep=100)

    gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":

    if supports_pdl():
        validate(1024)
        benchmark.run(print_data=True, show_plots=True, save_path=".")
    else:
        print("PDL is not supported on this device")
```
