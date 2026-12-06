本教程来自 Triton 官方示例 `07-extern-functions.py`，演示如何通过 `tl.extra.libdevice` 在 Triton GPU 内核中调用外部设备数学库函数（以张量逐元素反正弦 `asin` 为例），以及如何在默认库路径与自定义 LLVM Bitcode（`.bc`）路径之间切换，并覆盖 NVIDIA CUDA 与 AMD HIP/ROCm 两种后端配置。

## 概述：Libdevice（`tl.extra.libdevice`）外部函数机制

Triton 支持在内核中直接调用来自外部设备库的自定义函数。在本示例中，我们将使用 `libdevice` 数学库对输入张量执行逐元素的反正弦运算 `asin`。

关于全部可用 `libdevice` 函数的精确数学语义、定义域与误差界，请查阅官方参考文档：
- **NVIDIA CUDA 后端**：[CUDA libdevice-users-guide](https://docs.nvidia.com/cuda/libdevice-users-guide/index.html)
- **AMD HIP / ROCm 后端**：[HIP device-lib source code（OCML 源码）](https://github.com/ROCm/llvm-project/tree/amd-staging/amd/device-libs/ocml/src)

在 Triton 的 `libdevice.py` 封装层中，官方将**执行相同数学计算但作用于不同数据类型的底层设备函数**聚合在了统一的 Python 接口下。例如，`__nv_asin` 与 `__nv_asinf` 都用于计算输入值的反正弦主值（principal value of the arc sine），其中：
- `__nv_asin` 作用于双精度浮点数 `double`（`float64`）；
- `__nv_asinf` 作用于单精度浮点数 `float`（`float32`）。

在编译期间，Triton 会根据输入和输出张量的元素数据类型，自动分派并选中对应的底层设备函数符号，无需用户在内核代码中手动区分精度后缀。

## 第一部分：`asin` 内核实现（`asin Kernel`）

下面给出完整的内核定义与依赖导入。我们从 `triton.language.extra` 导入 `libdevice`，并在标准的 1D 分块逐元素内核中对加载到片上寄存器的张量块 `x` 调用 `libdevice.asin(x)`，最后带越界掩码写回全局显存：

```python
import torch

import triton
import triton.language as tl
import inspect
import os
from triton.language.extra import libdevice

from pathlib import Path

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def asin_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = libdevice.asin(x)
    tl.store(y_ptr + offsets, x, mask=mask)
```

关键结构说明：
- `DEVICE = triton.runtime.driver.active.get_active_torch_device()`：通过 Triton 运行时驱动查询当前激活的 GPU 设备，使同一份脚本可无缝运行于 NVIDIA CUDA 与 AMD ROCm 平台。
- `offsets = block_start + tl.arange(0, BLOCK_SIZE)` 与 `mask = offsets < n_elements`：标准一维块级索引与尾部越界保护掩码，确保当总元素数 `n_elements`（本例为 `98432`）不是 `BLOCK_SIZE`（`1024`）的整数倍时，末尾 Program 实例不会发生非法显存读写。
- `x = libdevice.asin(x)`：对当前 Program 块内的全部元素执行逐元素外部数学函数调用。由于 `x` 为 `torch.rand` 默认生成的 `float32` 张量，在 NVIDIA CUDA 后端会自动解析为 `__nv_asinf`，在 AMD HIP 后端则自动解析为 `__ocml_asin_f32`。

## 第二部分：使用默认的 `libdevice` 库路径

最简便的用法是直接启动内核，复用编码在 `triton/language/math.py`（以及对应后端驱动配置）中的默认 `libdevice` 库路径，无需显式传递 `extern_libs` 参数：

```python
# We can use the default libdevice library path encoded in `triton/language/math.py`

torch.manual_seed(0)
size = 98432
x = torch.rand(size, device=DEVICE)
output_triton = torch.zeros(size, device=DEVICE)
output_torch = torch.asin(x)
assert x.is_cuda and output_triton.is_cuda
n_elements = output_torch.numel()
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
asin_kernel[grid](x, output_triton, n_elements, BLOCK_SIZE=1024)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')
```

说明：
- `torch.rand(size, device=DEVICE)` 生成区间 $[0, 1)$ 上均匀分布的单精度随机张量，完全落入反正弦函数 $\arcsin(x)$ 的有效实数定义域 $[-1, 1]$ 内。
- `output_torch = torch.asin(x)` 作为 PyTorch 参考真值；由于 PyTorch CUDA 的 `asin` 同样基于 CUDA 数学库实现，两者逐元素最大绝对误差 `torch.max(torch.abs(output_torch - output_triton))` 通常为 `0.0`（或至多 1 ULP 级别的浮点舍入差异）。

## 第三部分：自定义 `libdevice` 库路径（CUDA 与 HIP/ROCm 适配）

除了默认路径之外，我们还可以在启动内核时通过关键字参数 `extern_libs` 显式传入外部 LLVM Bitcode 库文件路径，覆盖默认绑定。由于 NVIDIA CUDA 与 AMD HIP 后端所使用的设备数学库文件名及依赖结构不同，代码通过 `is_cuda()` 与 `is_hip()` 检测当前编译目标后端并分别构造 `extern_libs` 字典：

- **CUDA 后端（`backend == "cuda"`）**：指向 Triton 仓库内置的 `third_party/nvidia/backend/lib/libdevice.10.bc`，字典键名为 `'libdevice'`。
- **HIP / ROCm 后端（`backend == "hip"`）**：指向 `third_party/amd/backend/lib/` 目录下的两个核心 bitcode 库——`ocml.bc`（Open Compute Math Library，数学函数实现）与 `ockl.bc`（Open Compute Kernel Library，底层内核辅助原语），字典键名分别为 `'ocml'` 与 `'ockl'`。
- **未知后端**：抛出 `RuntimeError('unknown backend')`。

```python
# We can also customize the libdevice library path by passing the path to the `libdevice` library to the `asin` kernel.
def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


current_file = inspect.getfile(inspect.currentframe())
current_dir = Path(os.path.dirname(os.path.abspath(current_file)))

if is_cuda():
    libdir = current_dir.parent.parent / 'third_party/nvidia/backend/lib'
    extern_libs = {'libdevice': str(libdir / 'libdevice.10.bc')}
elif is_hip():
    libdir = current_dir.parent.parent / 'third_party/amd/backend/lib'
    extern_libs = {}
    libs = ["ocml", "ockl"]
    for lib in libs:
        extern_libs[lib] = str(libdir / f'{lib}.bc')
else:
    raise RuntimeError('unknown backend')

output_triton = torch.empty_like(x)
asin_kernel[grid](x, output_triton, n_elements, BLOCK_SIZE=1024, extern_libs=extern_libs)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')
```

说明：
- 在启动语句 `asin_kernel[grid](x, output_triton, n_elements, BLOCK_SIZE=1024, extern_libs=extern_libs)` 中，`extern_libs` 是 Triton JIT 编译器的保留启动配置参数（与 `num_warps`、`num_stages` 同级），不会作为 GPU 内核形参传入 `asin_kernel`，而是在编译期交由 LLVM Bitcode 链接阶段解析对应库路径。
- 上述相对路径 `current_dir.parent.parent / 'third_party/...'` 对应 Triton 源码树中的目录布局（脚本位于 `python/tutorials/07-extern-functions.py`）；若在独立安装环境中自定义路径，可将 `extern_libs` 替换为系统 CUDA Toolkit（例如 `/usr/local/cuda/nvvm/libdevice/libdevice.10.bc`）或用户自行编译生成的自定义 `.bc` 文件绝对路径。

## 完整官方源码归档（`07-extern-functions.py`）

{% details 展开查看官方完整单文件源码（100% 逐字保留，共 99 行） %}

```python
"""
Libdevice (`tl.extra.libdevice`) function
==============================
Triton can invoke a custom function from an external library.
In this example, we will use the `libdevice` library to apply `asin` on a tensor.

Please refer to `CUDA libdevice-users-guide <https://docs.nvidia.com/cuda/libdevice-users-guide/index.html>`_ and/or `HIP device-lib source code <https://github.com/ROCm/llvm-project/tree/amd-staging/amd/device-libs/ocml/src>`_ regarding the semantics of all available libdevice functions.

In `libdevice.py`, we try to aggregate functions with the same computation but different data types together.
For example, both `__nv_asin` and `__nv_asinf` calculate the principal value of the arc sine of the input, but `__nv_asin` operates on `double` and `__nv_asinf` operates on `float`.
Triton automatically selects the correct underlying device function to invoke based on input and output types.
"""

# %%
#  asin Kernel
# ------------

import torch

import triton
import triton.language as tl
import inspect
import os
from triton.language.extra import libdevice

from pathlib import Path

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def asin_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x = libdevice.asin(x)
    tl.store(y_ptr + offsets, x, mask=mask)


# %%
#  Using the default libdevice library path
# -----------------------------------------
# We can use the default libdevice library path encoded in `triton/language/math.py`

torch.manual_seed(0)
size = 98432
x = torch.rand(size, device=DEVICE)
output_triton = torch.zeros(size, device=DEVICE)
output_torch = torch.asin(x)
assert x.is_cuda and output_triton.is_cuda
n_elements = output_torch.numel()
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
asin_kernel[grid](x, output_triton, n_elements, BLOCK_SIZE=1024)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')


# %%
#  Customize the libdevice library path
# -------------------------------------
# We can also customize the libdevice library path by passing the path to the `libdevice` library to the `asin` kernel.
def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


current_file = inspect.getfile(inspect.currentframe())
current_dir = Path(os.path.dirname(os.path.abspath(current_file)))

if is_cuda():
    libdir = current_dir.parent.parent / 'third_party/nvidia/backend/lib'
    extern_libs = {'libdevice': str(libdir / 'libdevice.10.bc')}
elif is_hip():
    libdir = current_dir.parent.parent / 'third_party/amd/backend/lib'
    extern_libs = {}
    libs = ["ocml", "ockl"]
    for lib in libs:
        extern_libs[lib] = str(libdir / f'{lib}.bc')
else:
    raise RuntimeError('unknown backend')

output_triton = torch.empty_like(x)
asin_kernel[grid](x, output_triton, n_elements, BLOCK_SIZE=1024, extern_libs=extern_libs)
print(output_torch)
print(output_triton)
print(f'The maximum difference between torch and triton is '
      f'{torch.max(torch.abs(output_torch - output_triton))}')
```

{% enddetails %}
