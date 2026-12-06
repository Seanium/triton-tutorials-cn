本教程展示如何在 Triton 中实现**分组矩阵乘法（Grouped GEMM）**。与标准批量矩阵乘法（Batched GEMM）要求组内所有矩阵形状完全一致不同，Grouped GEMM 允许在**单次核函数启动（Single Kernel Launch）**中并行计算一组尺寸各异的矩阵乘法 $C_g = A_g B_g$（$g = 0, 1, \dots, G-1$）。该内核通过启动**固定数量的 CTA（Cooperative Thread Array）**并在设备端执行静态步进调度，将所有子问题的输出分块（Tile）无缝平铺到全部 SM 上，并同时提供面向 NVIDIA Hopper（SM90+）架构的 **TMA（Tensor Memory Accelerator）FP16 / FP8** 加速变体。

## 1. 教程说明与硬件环境探测

官方源码开头简明扼要地定义了本内核的核心设计思想：

> **分组矩阵乘法（Group GEMM）**：该分组 GEMM 内核启动固定数量的 CTA 来计算一组矩阵乘法；调度策略为静态调度，并在设备端（on device）完成。

源码首先声明 NVIDIA MIT 许可协议，导入 `typing.Optional`、`torch`、`triton` 与 `triton.language as tl`，并定义以下三个运行时硬件能力探测辅助函数：

- `DEVICE`：获取当前激活的 Triton 运行时后端对应的 PyTorch 设备对象。
- `is_cuda()`：检查当前编译目标后端是否为 `"cuda"`。
- `supports_tma()`：判断当前设备是否为 CUDA 且计算能力主版本号 $\ge 9$（即 NVIDIA Hopper SM90 及更新的 Blackwell 架构），用于决定是否启用硬件 TMA 路径。
- `num_sms()`：在 CUDA 后端下动态查询 GPU 的物理流多处理器数量（`multi_processor_count`）；在非 CUDA 后端下回退为默认值 `148`。

```python
"""
Group GEMM
============================
This group gemm kernel launches a fixed number of CTA to compute a group
of gemms. The scheduling is static and we do it on device.
"""

# Copyright (c) 2023 - 2025 NVIDIA Corporation & Affiliates. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from typing import Optional
import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_tma():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def num_sms():
    if is_cuda():
        return torch.cuda.get_device_properties("cuda").multi_processor_count
    return 148
```

## 2. 基础分组矩阵乘内核（`grouped_matmul_kernel`）

### 2.1 自动调优搜索空间与接口参数

`grouped_matmul_kernel` 使用 `@triton.autotune` 定义了 6 组搜索配置，调优维度涵盖分块尺寸 `(BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)` 以及逻辑并发 CTA 数 `NUM_SM`（取值为 `84`、`128` 或实际物理 SM 数 `num_sms()`），并以 `key=['group_size']` 作为调优缓存键。

内核的设备端输入参数组织如下：

| 参数名 | 形状 / 类型 | 含义说明 |
| :--- | :--- | :--- |
| `group_a_ptrs`, `group_b_ptrs`, `group_c_ptrs` | 设备端 1D 张量（`int64` 指针数组） | 存储组内每个矩阵 $A_g, B_g, C_g$ 的起始设备地址 |
| `group_gemm_sizes` | 设备端张量，逻辑形状 `[group_size, 3]`（`int32`） | 第 0 维为问题索引 $g$，第 1 维连续存放该问题的 $\langle M, N, K \rangle$ |
| `g_lds` | 设备端张量，逻辑形状 `[group_size, 3]`（`int32`） | 第 0 维为问题索引 $g$，第 1 维连续存放主维度步长 $\langle \text{lda}, \text{ldb}, \text{ldc} \rangle$ |
| `group_size` | 标量整数 | 当前分组中包含的 GEMM 问题总数 $G$ |
| `NUM_SM` | `tl.constexpr` | 虚拟 SM 数量，同时也是本次启动的固定 1D Grid 大小 |
| `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K` | `tl.constexpr` | GEMM 三维分块尺寸 |

### 2.2 设备端持久化 Tile 调度与主循环

每个 CTA 启动时读取自身全局编号 `tile_idx = tl.program_id(0)`，并维护已完成子问题的累计分块边界 `last_problem_end = 0`。随后沿 `for g in range(group_size):` 依次扫描每个 GEMM 子问题：

1. **读取子问题尺寸并计算分块数**：从 `group_gemm_sizes` 加载当前问题 $g$ 的 `gm, gn, gk`，计算该问题在 $M$、$N$ 方向上的分块数 `num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)`、`num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)` 及总分块数 `num_tiles = num_m_tiles * num_n_tiles`。
2. **判断当前 CTA 是否命中该子问题**：进入 `while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):` 循环。只要当前 `tile_idx` 落在当前问题所占的全局 Tile 区间 $[\text{last\_problem\_end},\ \text{last\_problem\_end} + \text{num\_tiles})$ 内，该 CTA 就持续领取出块进行计算：
   - 加载当前问题的步长 `lda, ldb, ldc`，并从指针数组中读取基址并转换为 `tl.pointer_type(tl.float16)`。
   - 计算当前 Tile 在问题 $g$ 内部的局部二维坐标：`tile_idx_in_gemm = tile_idx - last_problem_end`，按行优先映射为 `tile_m_idx = tile_idx_in_gemm // num_n_tiles` 与 `tile_n_idx = tile_idx_in_gemm % num_n_tiles`。
   - 构造输入块指针 `a_ptrs` 与 `b_ptrs`，初始化 `float32` 累加器 `accumulator`，沿 $K$ 维以 `BLOCK_SIZE_K` 步进执行标准分块矩阵乘。循环内部调用 `tl.multiple_of(a_ptrs, [16, 16])` 与 `tl.multiple_of(b_ptrs, [16, 16])`，向 Triton 编译器提供 16 元素对齐提示，从而启用向量化加载与合理的软件流水线（Loop Pipelining）。
   - **完整分块假设**：源码中以注释明确指出 `# assume full tile for now` 与 `# assumes full tile for now`，因此该基础版本未在 `tl.load` 与 `tl.store` 中附加越界掩码（Mask），要求 $M, N, K$ 为对应分块尺寸的整数倍。
   - 将 FP32 累加结果转为 FP16 写回 `c_ptrs`，然后以 `tile_idx += NUM_SM` 按步长推进至下一个待处理的全局 Tile。
3. **推进问题边界**：退出 `while` 循环后更新 `last_problem_end = last_problem_end + num_tiles`，准备进入下一个 GEMM 子问题。

```python
@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 84,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 128,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 64,
            'BLOCK_SIZE_N': 64,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 84,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 64,
            'BLOCK_SIZE_N': 64,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 128,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 64,
            'NUM_SM': num_sms(),
        }),
        triton.Config({
            'BLOCK_SIZE_M': 64,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 64,
            'NUM_SM': num_sms(),
        }),
    ],
    key=['group_size'],
)
@triton.jit
def grouped_matmul_kernel(
    # device tensor of matrices pointers
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    # device tensor of gemm sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <M, N, K> of each gemm
    group_gemm_sizes,
    # device tensor of leading dimension sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <lda, ldb, ldc> of each gemm
    g_lds,
    # number of gemms
    group_size,
    # number of virtual SM
    NUM_SM: tl.constexpr,
    # tile sizes
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for g in range(group_size):
        # get the gemm size of the current problem
        gm = tl.load(group_gemm_sizes + g * 3)
        gn = tl.load(group_gemm_sizes + g * 3 + 1)
        gk = tl.load(group_gemm_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles
        # iterate through the tiles in the current gemm problem
        while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
            # pick up a tile from the current gemm problem
            k = gk
            lda = tl.load(g_lds + g * 3)
            ldb = tl.load(g_lds + g * 3 + 1)
            ldc = tl.load(g_lds + g * 3 + 2)
            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(tl.float16))
            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(tl.float16))
            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(tl.float16))
            # figure out tile coordinates
            tile_idx_in_gemm = tile_idx - last_problem_end
            tile_m_idx = tile_idx_in_gemm // num_n_tiles
            tile_n_idx = tile_idx_in_gemm % num_n_tiles

            # do regular gemm here
            offs_am = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_bn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + offs_am[:, None] * lda + offs_k[None, :]
            b_ptrs = b_ptr + offs_k[:, None] * ldb + offs_bn[None, :]
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
                # hint to Triton compiler to do proper loop pipelining
                tl.multiple_of(a_ptrs, [16, 16])
                tl.multiple_of(b_ptrs, [16, 16])
                # assume full tile for now
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                accumulator += tl.dot(a, b)
                a_ptrs += BLOCK_SIZE_K
                b_ptrs += BLOCK_SIZE_K * ldb
            c = accumulator.to(tl.float16)

            offs_cm = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_cn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + ldc * offs_cm[:, None] + offs_cn[None, :]

            # assumes full tile for now
            tl.store(c_ptrs, c)

            # go to the next tile by advancing NUM_SM
            tile_idx += NUM_SM

        # get ready to go to the next gemm problem
        last_problem_end = last_problem_end + num_tiles
```

## 3. 主机端封装与设备端元数据打包（`group_gemm_fn`）

`group_gemm_fn(group_A, group_B)` 负责在主机端校验输入列表长度一致以及每对矩阵的内积维度匹配（`A.shape[1] == B.shape[0]`），为每个子问题分配输出张量 `C = torch.empty((M, N), device=DEVICE, dtype=A.dtype)`，并收集三类元数据：

1. **原始设备指针地址**：调用 `A.data_ptr()`、`B.data_ptr()`、`C.data_ptr()` 分别存入列表，再转换为设备端 64 位整数张量 `d_a_ptrs`、`d_b_ptrs`、`d_c_ptrs`。
2. **矩阵尺寸三元组**：依次拼接 `[M, N, K]`，构造 `torch.int32` 设备张量 `d_g_sizes`。
3. **主维度步长三元组**：依次拼接 `[A.stride(0), B.stride(0), C.stride(0)]`，构造 `torch.int32` 设备张量 `d_g_lds`。

最后通过 `grid = lambda META: (META['NUM_SM'], )` 启动固定数量（由自动调优选择）的 CTA 网格并执行 `grouped_matmul_kernel`。

```python
def group_gemm_fn(group_A, group_B):
    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    A_addrs = []
    B_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    group_C = []
    for i in range(group_size):
        A = group_A[i]
        B = group_B[i]
        assert A.shape[1] == B.shape[0]
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), device=DEVICE, dtype=A.dtype)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        g_lds += [A.stride(0), B.stride(0), C.stride(0)]

    # note these are device tensors
    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)
    # we use a fixed number of CTA, and it's auto-tunable
    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_kernel[grid](
        d_a_ptrs,
        d_b_ptrs,
        d_c_ptrs,
        d_g_sizes,
        d_g_lds,
        group_size,
    )

    return group_C
```

## 4. Hopper TMA 加速版本（`grouped_matmul_tma_kernel` 与 `group_gemm_tma_fn`）

面向 NVIDIA Hopper（SM90）及更新架构，教程提供了基于 **TMA（Tensor Memory Accelerator）** 的分组矩阵乘内核 `grouped_matmul_tma_kernel`，同时支持 **FP16**（`tl.float16`）与 **FP8**（`tl.float8e4nv`，对应 PyTorch `torch.float8_e4m3fn`）。其关键实现差异如下：

1. **更大的分块与流水线调优空间（`tma_configs`）**：固定 `BM = 128`，搜索 `BN in [128, 256]`、`BK in [64, 128]`、`num_stages in [3, 4]`、`num_warps in [4, 8]`（共 16 组配置）；发射网格固定设为物理 SM 数量 `NUM_SM = num_sms()`。
2. **外提的设备端 TMA 描述符构造**：在 `for g in range(group_size):` 中先用 `if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:` 判断当前 CTA 是否至少需要处理问题 $g$ 的一个 Tile。若命中，则在进入 `while` 循环**之前**一次性读取 `lda, ldb, ldc` 及基址 `a_ptr, b_ptr, c_ptr`，并调用 `tl.make_tensor_descriptor` 在设备端动态构造三个 2D 张量描述符 `a_desc`、`b_desc`、`c_desc`，避免在每个 Tile 迭代中重复构造。
3. **转置 $B$ 矩阵布局（$K$-主序）**：`group_gemm_tma_fn` 要求传入的 $B$ 矩阵形状为 `(N, K)`（即 `assert A.shape[1] == B.shape[1]`），`b_desc` 声明 `shape=[gn, gk], strides=[ldb, 1], block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K]`，主循环通过 `a_desc.load([offs_am, kk * BLOCK_SIZE_K])` 与 `b_desc.load([offs_bn, kk * BLOCK_SIZE_K])` 异步加载后执行 `accumulator += tl.dot(a, b.T)`，最终通过 `c_desc.store([offs_cm, offs_cn], c)` 写回。
4. **全局显存分配器（`triton.set_allocator`）**：设备端动态构造 TMA 描述符需要在全局显存中分配临时描述符缓冲区，因此 `group_gemm_tma_fn` 定义了 `alloc_fn(size, alignment, stream)` 并调用 `triton.set_allocator(alloc_fn)` 进行注册。

```python
tma_configs = [
    triton.Config({'BLOCK_SIZE_M': BM, 'BLOCK_SIZE_N': BN, 'BLOCK_SIZE_K' : BK}, num_stages=s, num_warps=w) \
    for BM in [128]\
    for BN in [128, 256]\
    for BK in [64, 128]\
    for s in ([3, 4])\
    for w in [4, 8]\
]


@triton.autotune(
    tma_configs,
    key=['group_size'],
)
@triton.jit
def grouped_matmul_tma_kernel(
    # device tensor of matrices pointers
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    # device tensor of gemm sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <M, N, K> of each gemm
    group_gemm_sizes,
    # device tensor of leading dimension sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <lda, ldb, ldc> of each gemm
    g_lds,
    # number of gemms
    group_size,
    # number of virtual SM
    NUM_SM: tl.constexpr,
    # tile sizes
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    # is the output FP8 or FP16
    FP8: tl.constexpr,
):
    dtype = tl.float8e4nv if FP8 else tl.float16
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for g in range(group_size):
        # get the gemm size of the current problem
        gm = tl.load(group_gemm_sizes + g * 3)
        gn = tl.load(group_gemm_sizes + g * 3 + 1)
        gk = tl.load(group_gemm_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles
        if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            # pick up a tile from the current gemm problem
            lda = tl.load(g_lds + g * 3)
            ldb = tl.load(g_lds + g * 3 + 1)
            ldc = tl.load(g_lds + g * 3 + 2)

            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(dtype))
            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(dtype))
            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(dtype))

            a_desc = tl.make_tensor_descriptor(
                a_ptr,
                shape=[gm, gk],
                strides=[lda, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            )

            b_desc = tl.make_tensor_descriptor(
                b_ptr,
                shape=[gn, gk],
                strides=[ldb, 1],
                block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
            )
            c_desc = tl.make_tensor_descriptor(
                c_ptr,
                shape=[gm, gn],
                strides=[ldc, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
            )

            # iterate through the tiles in the current gemm problem
            while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
                k = gk
                # figure out tile coordinates
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx = tile_idx_in_gemm // num_n_tiles
                tile_n_idx = tile_idx_in_gemm % num_n_tiles

                # do regular gemm here
                offs_am = tile_m_idx * BLOCK_SIZE_M
                offs_bn = tile_n_idx * BLOCK_SIZE_N

                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
                    a = a_desc.load([offs_am, kk * BLOCK_SIZE_K])
                    b = b_desc.load([offs_bn, kk * BLOCK_SIZE_K])
                    accumulator += tl.dot(a, b.T)

                offs_cm = tile_m_idx * BLOCK_SIZE_M
                offs_cn = tile_n_idx * BLOCK_SIZE_N

                c = accumulator.to(dtype)
                c_desc.store([offs_cm, offs_cn], c)

                # go to the next tile by advancing NUM_SM
                tile_idx += NUM_SM

        # get ready to go to the next gemm problem
        last_problem_end = last_problem_end + num_tiles


def group_gemm_tma_fn(group_A, group_B):

    assert supports_tma()

    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    A_addrs = []
    B_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    group_C = []
    for i in range(group_size):
        A = group_A[i]
        B = group_B[i]
        assert A.shape[1] == B.shape[1]
        M, K = A.shape
        N, K = B.shape
        C = torch.empty((M, N), device=DEVICE, dtype=A.dtype)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        g_lds += [A.stride(0), B.stride(0), C.stride(0)]
    # note these are device tensors
    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)

    # we use a fixed number of CTA, and it's auto-tunable

    # TMA descriptors require a global memory allocation
    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_tma_kernel[grid](d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size,
                                    FP8=torch.float8_e4m3fn == group_A[0].dtype, NUM_SM=num_sms())
    return group_C
```

## 5. 异构尺寸分组正确性验证

测试代码构造了 4 组不同尺寸的 FP16 方阵乘法：$1024 \times 1024$、$512 \times 512$、$256 \times 256$ 与 $128 \times 128$，同时准备转置连续版本 `B_T = B.T.contiguous()` 供 TMA 内核使用，并与逐个调用 `torch.matmul(a, b)` 的参考输出在 `atol=1e-2, rtol=1e-2` 容差内逐一比对。

```python
group_m = [1024, 512, 256, 128]
group_n = [1024, 512, 256, 128]
group_k = [1024, 512, 256, 128]
group_A = []
group_B = []
group_B_T = []
assert len(group_m) == len(group_n)
assert len(group_n) == len(group_k)
group_size = len(group_m)
for i in range(group_size):
    M = group_m[i]
    N = group_n[i]
    K = group_k[i]
    A = torch.rand((M, K), device=DEVICE, dtype=torch.float16)
    B = torch.rand((K, N), device=DEVICE, dtype=torch.float16)
    B_T = B.T.contiguous()
    group_A.append(A)
    group_B.append(B)
    group_B_T.append(B_T)

tri_out = group_gemm_fn(group_A, group_B)
ref_out = [torch.matmul(a, b) for a, b in zip(group_A, group_B)]
for i in range(group_size):
    assert torch.allclose(ref_out[i], tri_out[i], atol=1e-2, rtol=1e-2)

if supports_tma():
    tri_tma_out = group_gemm_tma_fn(group_A, group_B_T)
    for i in range(group_size):
        assert torch.allclose(ref_out[i], tri_tma_out[i], atol=1e-2, rtol=1e-2)
```

## 6. 性能基准测试与官方结果

为了剥离主机端指针数组打包与张量准备开销、纯粹度量核函数执行延迟，源码定义了三个精简的基准入口函数：

- `triton_perf_fn`：直接以预先构造好的设备端元数据张量启动 `grouped_matmul_kernel`。
- `triton_tma_perf_fn`：直接启动 Hopper `grouped_matmul_tma_kernel`。
- `torch_perf_fn`：以 Python 循环依次调用 `torch.matmul(a, b)`（底层对应 cuBLAS 顺序执行）。

随后定义了两组 `@triton.testing.perf_report` 基准测试（纵轴为运行时间 `runtime(ms)`，越低越快；在支持 TMA 的 SM90+ 设备上自动追加第三条红色 `Triton + TMA` 曲线）：

1. **方阵分组基准（`benchmark_square_matrices`）**：固定 `group_size = 4`，测试 4 组 $N \times N$ FP16 方阵乘法，其中 $N \in \{128, 256, 512, 1024\}$。
2. **大权重窄批处理基准（`benchmark_batches`）**：固定 `group_size = 4` 与 $N = 8192, K = 8192$（源码图表名标注为 `group-gemm-performance-m-8192-k-8192`），扫描批量行数 $M \in \{128, 256, 512, 1024\}$，并分别为常规内核与 TMA 内核维护各自的步长数组 `d_g_lds` 与 `d_g_t_lds`。

![官方基准图 1（benchmark_square_matrices）：4 组 $N \times N$ FP16 方阵分组矩阵乘的运行时间（ms，越低越好）。在 $N = 128, 256, 512$ 区间，Triton 单核持久调度将延迟从 cuBLAS 顺序执行的约 0.023–0.033 ms 降至 0.012–0.018 ms（约 1.8×–1.9× 加速），在 $N = 1024$ 时仍保持约 0.060 ms vs 0.074 ms 的明显优势。](/assets/images/sphx_glr_08-grouped-gemm_001.png)

![官方基准图 2（benchmark_batches）：4 组 $M \times 8192 \times 8192$ FP16 分组矩阵乘随 $M$ 变化的运行时间（ms，越低越好）。在 $M = 128, 256$ 时二者接近；在 $M = 512$ 时 cuBLAS 出现明显的波次量化跃升（约 2.13 ms），而 Triton 呈平滑线性增长（约 1.48 ms，领先约 1.44×）；当 $M = 1024$ 且单个矩阵乘本身已充分饱和 GPU SM 时，cuBLAS（约 2.64 ms）反超基础版 Triton（约 2.87 ms）。](/assets/images/sphx_glr_08-grouped-gemm_002.png)

```python
# only launch the kernel, no tensor preparation here to remove all overhead
def triton_perf_fn(a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size):
    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_kernel[grid](
        a_ptrs,
        b_ptrs,
        c_ptrs,
        sizes,
        lds,
        group_size,
    )


def triton_tma_perf_fn(a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size, dtype):
    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_tma_kernel[grid](a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size, FP8=torch.float8_e4m3fn == dtype,
                                    NUM_SM=num_sms())


def torch_perf_fn(group_A, group_B):
    for a, b in zip(group_A, group_B):
        torch.matmul(a, b)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        # argument names to use as an x-axis for the plot
        x_names=['N'],
        x_vals=[2**i for i in range(7, 11)],  # different possible values for `x_name`
        line_arg='provider',
        # argument name whose value corresponds to a different line in the plot
        # possible values for `line_arg``
        line_vals=['cublas', 'triton'] + (['triton-tma'] if supports_tma() else []),
        # label name for the lines
        line_names=["cuBLAS", "Triton"] + (['Triton + TMA'] if supports_tma() else []),
        # line styles
        styles=[('green', '-'), ('blue', '-')] + ([('red', '-')] if supports_tma() else []),
        ylabel="runtime(ms)",  # label name for the y-axis
        plot_name="group-gemm-performance",
        # name for the plot. Used also as a file name for saving the plot.
        args={},
    ))
def benchmark_square_matrices(N, provider):
    group_size = 4
    group_A = []
    group_B = []
    group_B_T = []
    A_addrs = []
    B_addrs = []
    B_T_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    group_C = []
    for i in range(group_size):
        A = torch.rand((N, N), device=DEVICE, dtype=torch.float16)
        B = torch.rand((N, N), device=DEVICE, dtype=torch.float16)
        C = torch.empty((N, N), device=DEVICE, dtype=torch.float16)
        B_T = B.T.contiguous()
        group_A.append(A)
        group_B.append(B)
        group_B_T.append(B_T)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        B_T_addrs.append(B_T.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [N, N, N]
        g_lds += [N, N, N]

    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_b_t_ptrs = torch.tensor(B_T_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)

    quantiles = [0.5, 0.2, 0.8]
    if provider == 'cublas':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch_perf_fn(group_A, group_B), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size), quantiles=quantiles)
    if provider == 'triton-tma':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_tma_perf_fn(d_a_ptrs, d_b_t_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size, dtype=torch.
                                       float16), quantiles=quantiles)
    return ms, min_ms, max_ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        # argument names to use as an x-axis for the plot
        x_names=['M'],
        x_vals=[2**i for i in range(7, 11)],  # different possible values for `x_name`
        line_arg='provider',
        # argument name whose value corresponds to a different line in the plot
        # possible values for `line_arg``
        line_vals=['cublas', 'triton'] + (['triton-tma'] if supports_tma() else []),
        # label name for the lines
        line_names=["cuBLAS", "Triton"] + (['Triton + TMA'] if supports_tma() else []),
        # line styles
        styles=[('green', '-'), ('blue', '-')] + ([('red', '-')] if supports_tma() else []),
        ylabel="runtime(ms)",  # label name for the y-axis
        plot_name="group-gemm-performance-m-8192-k-8192",
        # name for the plot. Used also as a file name for saving the plot.
        args={},
    ))
def benchmark_batches(M, provider):
    N = 8192
    K = 8192
    group_size = 4
    group_A = []
    group_B = []
    group_B_T = []
    A_addrs = []
    B_addrs = []
    B_T_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    g_T_lds = []
    group_C = []
    for i in range(group_size):
        A = torch.rand((M, K), device=DEVICE, dtype=torch.float16)
        B = torch.rand((K, N), device=DEVICE, dtype=torch.float16)
        C = torch.empty((M, N), device=DEVICE, dtype=torch.float16)
        B_T = B.T.contiguous()
        group_A.append(A)
        group_B.append(B)
        group_B_T.append(B_T)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        B_T_addrs.append(B_T.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        g_lds += [A.stride(0), B.stride(0), C.stride(0)]
        g_T_lds += [A.stride(0), B_T.stride(0), C.stride(0)]

    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_b_t_ptrs = torch.tensor(B_T_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)
    d_g_t_lds = torch.tensor(g_T_lds, dtype=torch.int32, device=DEVICE)

    quantiles = [0.5, 0.2, 0.8]
    if provider == 'cublas':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch_perf_fn(group_A, group_B), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size), quantiles=quantiles)
    if provider == 'triton-tma':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_tma_perf_fn(d_a_ptrs, d_b_t_ptrs, d_c_ptrs, d_g_sizes, d_g_t_lds, group_size, dtype=torch.
                                       float16), quantiles=quantiles)
    return ms, min_ms, max_ms


benchmark_square_matrices.run(show_plots=True, print_data=True)
benchmark_batches.run(show_plots=True, print_data=True)
```
