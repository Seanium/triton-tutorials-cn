Warpgroup 矩阵乘累加（Warp-Group MMA，亦称 **WGMMA** 或 **MMAv3**）是 NVIDIA Hopper 架构（SM90）专属的张量核（Tensor Core）矩阵乘累加指令。与早期的同步指令不同，WGMMA 指令具有**异步（Asynchronous）**执行语义，这意味着它能够与其他指令（如 TMA 数据搬运或寄存器计算）进行流水线重叠执行。

在本教程中，我们将系统介绍如何在 Gluon 中使用 WGMMA：首先通过一个单块（Single-Tile）最小内核剖析 WGMMA 的指令形状、布局约束与异步代理（Async Proxy）内存序规则；随后构建一个支持转置视图的分块矩阵乘法（Blocked Matmul）内核，并基于 SM 资源约束筛选配置进行基准测试；最后利用双缓冲（Double Buffering）将 WGMMA 流水线化，直观展示异步重叠执行与超参数重调对实际吞吐量（TFLOPS）的影响。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/05-wgmma.py`，完整保留 100% 可运行的 Python/Gluon 源码，并对全部文档字符串、单元说明、代码注释及实测数据表进行逐段中文精译。

---

## 环境依赖与 Hopper 架构检测

首先导入测试与内核开发所需的模块，包括 Gluon 核心语言接口 `gl` 以及 Hopper 专属原语：`TensorDescriptor`、`tma`、`mbarrier`、`fence_async_shared`、`warpgroup_mma_init`、`warpgroup_mma` 与 `warpgroup_mma_wait`。同时定义 `is_hopper()` 检查当前 CUDA 设备的计算能力主版本号是否为 `9`（SM90）。

```python
import pytest
import torch
import triton
import itertools
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    tma,
    mbarrier,
    fence_async_shared,
    warpgroup_mma_init,
    warpgroup_mma,
    warpgroup_mma_wait,
)


def is_hopper():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] == 9


if __name__ == "__main__" and not is_hopper():
    raise RuntimeError("This tutorial requires a Hopper NVIDIA GPU")
```

---

## WGMMA 核心语义、指令形状与内存序规则

下面我们先通过一个以 `grid = (1, )` 启动的极简内核来说明 WGMMA 的用法，该内核仅对一个小张量执行单次矩阵乘累加。

### 1. 操作数驻留位置与指令形状 `[m, n, k]`

`warpgroup_mma` 执行矩阵乘累加运算：

$$D = A \cdot B + C$$

各操作数的存储位置要求如下：
- **左操作数 $A$**：可以通过**寄存器（Registers）**传入，也可以直接通过**共享内存（Shared Memory）**传入；
- **右操作数 $B$**：**必须**通过共享内存传入；
- **累加器输入 $C$**：**必须**通过寄存器传入。

`warpgroup_mma` 本身在底层会被分解为多条更小的 `wgmma.mma_async` PTX 指令，而硬件仅支持有限集合的指令形状（Instruction Shape），记为 `[m, n, k]`：

- **`k`**：恒等于 $\dfrac{256}{\text{A.dtype.primitive\_bitwidth}}$（例如 FP16/BF16 时 $k = 256 / 16 = 16$，FP8/INT8 时 $k = 256 / 8 = 32$）；
- **`m`**：恒等于 $16$；
- **`n`**：按数据类型遵循以下约束：
  - 对于浮点数据类型（Floating Point），`n` 必须是 $8$ 的正整数倍，且最大不超过 $256$（即 $n \in \{8, 16, 24, \dots, 256\}$）；
  - WGMMA 同样支持 8 位整型（8-bit Integers），但 `n` 必须从以下集合中选取：

```text
224, 208, 192, 176, 160, 144, 128, 112, 96, 80, 64, 48, 32, 24, 16, 8
```

此外，`n` 的取值还必须同时满足两个分块约束：（1）`n` 必须能整除 MMA 分块的内维 `BLOCK_N`；（2）$n \le \text{maxN}$，其中 $\text{maxN}$ 按如下公式计算：

```python
mReps = ceildiv(M, m)
nReps = ceildiv(num_warps, mReps)
maxN = max(N // nReps, 8)
```

### 2. Warpgroup 划分（`warps_per_cta`）

`warpgroup_mma` 使用 `warps_per_cta` 在多个 Warp 之间切分矩阵乘任务，其切分方式与 `BlockedLayout.warps_per_cta` 在 Warp 维度平铺张量完全一致。`warps_per_cta` 最小不可分割的原子单元（Atom）是 `[4, 1]`。这意味着：
- WGMMA **至少需要 4 个 Warp**，这 4 个 Warp（共 128 个线程）共同组成一个 **Warp Group（线程束组）**；
- 要选择合法的 `warps_per_cta`，只需从原子 `[4, 1]` 出发，沿任意维度不断翻倍，直到乘积等于 `num_warps`；
- 由于单条指令沿 $M$ 维的原子大小 $m = 16$，且 $M$ 方向至少需要 4 个 Warp，因此 $M$ 维度尺寸**至少为 $64$**（$16 \times 4 = 64$）。

需要留意的是：当 `num_warps = 8` 时，我们既可以选择 `[4, 2]`，也可以选择 `[8, 1]`；回顾 `02-layouts` 中的内容，这种选择会影响后续归约（Reduction）等操作的性能。

### 3. 异步提交组与 Async Proxy 内存序（Fence 规则）

`warpgroup_mma` 是一项**异步操作**，其完成状态通过**提交组（Commit Groups）**追踪，机制类似于异步拷贝（`cp.async`）和 TMA 存储（`tma.async_store`）。每次发射一个 `warpgroup_mma` 操作时，它会自动隐式提交到一个 WGMMA 组中，随后我们可以调用 `warpgroup_mma_wait` 等待，直到未完成的在途（Outstanding）操作数降至指定阈值 `N`。

正因为 `warpgroup_mma` 是异步执行的，在该操作真正完成之前：
1. 即使结果位于寄存器中，我们也**不能读取**它；
2. 我们也**不能覆写**任何位于共享内存中的输入操作数。

关于共享内存访问代理（Proxy）与屏障（Fence）的三条核心规则如下：

1. **TMA 与 WGMMA 之间无需 Fence**：WGMMA 通过**异步代理（Async Proxy）**访问共享内存，而 TMA 同样通过异步代理访问共享内存，因此 TMA 加载与 WGMMA 指令之间**不需要**插入 `fence_async_shared()`。
2. **通用共享内存写（Generic Store）与 WGMMA 之间必须插入 Fence**：若通过常规线程存储（Generic Proxy）向共享内存写入操作数，则必须在写入与 `warpgroup_mma` 之间调用 `fence_async_shared()` 以确保访存顺序：

```python
b_smem.store(b)
fence_async_shared()
warpgroup_mma(a, b_smem, c, is_async=True)
```

3. **等待 WGMMA 完成后覆写共享内存的规则**：
   - WGMMA 的完成意味着它对共享内存的读取已全部结束，因此在 `warpgroup_mma_wait(num_outstanding=0, ...)` 之后，向共享内存输入缓冲区执行常规写入是安全的：

```python
d = warpgroup_mma(a, b_smem, c, is_async=True)
d = warpgroup_mma_wait(num_outstanding=0, deps=(d, ))
b_smem.store(b)
```

   - 如果左操作数 $A$ 是先经由共享内存加载（Shared Load）读入寄存器后再传入 WGMMA 的，那么 WGMMA 的完成同样隐含了该共享内存加载已完成，因此后续通过异步代理（如 TMA）覆写 `a_smem` 也**无需**额外 Fence：

```python
a = a_smem.load(dot_operand_layout)
d = warpgroup_mma(a, b_smem, c, is_async=True)
d = warpgroup_mma_wait(num_outstanding=0, deps=(d, ))
tma.async_load(a_desc, [0, 0], bar, a_smem)
```

---

## 极简单块 WGMMA 内核（`small_mma_kernel`）与正确性测试

接下来我们实现一个简单的基于 WGMMA 的单块矩阵乘内核，并对 `LHS_IN_REG`（左操作数是否经寄存器传入）与 `INSTR_SHAPE_N`（指令 $N$ 维尺寸）进行参数化，以观察它们对性能的影响。

```python
@gluon.jit
def small_mma_kernel(a_desc, b_desc, c_desc, d_desc,  #
                     LHS_IN_REG: gl.constexpr, INSTR_SHAPE_N: gl.constexpr, num_warps: gl.constexpr):
    # Load A, B, and C tiles.
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)

    # A has shape [M, K].
    a_smem = gl.allocate_shared_memory(a_desc.dtype, a_desc.block_type.shape, a_desc.layout)
    # B has shape [K, N].
    b_smem = gl.allocate_shared_memory(b_desc.dtype, b_desc.block_type.shape, b_desc.layout)
    # C has shape [M, N].
    c_smem = gl.allocate_shared_memory(c_desc.dtype, c_desc.block_type.shape, c_desc.layout)

    mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes + c_desc.block_type.nbytes)
    tma.async_load(a_desc, [0, 0], bar, a_smem)
    tma.async_load(b_desc, [0, 0], bar, b_smem)
    tma.async_load(c_desc, [0, 0], bar, c_smem)
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)

    # Let's parameterize the kernel over LHS_IN_REG and INSTR_SHAPE_N to see how
    # it can affect performance.
    m: gl.constexpr = 16
    k: gl.constexpr = 256 // a_desc.dtype.primitive_bitwidth
    n: gl.constexpr = INSTR_SHAPE_N
    warps_per_cta: gl.constexpr = [num_warps, 1]

    # The MMA shape is passed through the layout of `c`, which must always have
    # an NVMMADistributedLayout.
    c_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=warps_per_cta,
        instr_shape=[m, n, k],
    )

    # When A is passed through registers, it must have the following layout:
    a_reg_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0,
        parent=c_layout,
        k_width=32 // a_desc.dtype.primitive_bitwidth,
    )

    # When an operand is passed through shared memory, it must have an
    # NVMMASharedLayout. TMA requires using an NVMMASharedLayout.
    gl.static_assert(isinstance(a_smem.type.layout, gl.NVMMASharedLayout))
    gl.static_assert(isinstance(b_smem.type.layout, gl.NVMMASharedLayout))

    if LHS_IN_REG:
        a = a_smem.load(a_reg_layout)
    else:
        a = a_smem

    c = c_smem.load(c_layout)
    # Issue the async WGMMA. Note that `is_async=False` is the default value,
    # and all this does is immediately wait for 0 outstanding operations. In
    # this tutorial, we will always use `is_async=True`.
    #
    # Another important flag to consider is `use_acc`. When `use_acc=False`, the
    # `c` input is ignored and the accumulator is zero-initialized. This can be
    # an efficient way to zero the accumulator.
    d = warpgroup_mma(a, b_smem, c, is_async=True, use_acc=True)

    # To ensure correct ordering between `warpgroup_mma`, the wait, and uses of
    # the result, you must thread the `warpgroup_mma` result through the wait
    # via the `deps` argument and use the return value of the
    # `warpgroup_mma_wait`.
    #
    # Wait for 0 outstanding operations, so we know the WGMMA is complete.
    d = warpgroup_mma_wait(num_outstanding=0, deps=(d, ))

    d_smem = gl.allocate_shared_memory(d_desc.dtype, d_desc.block_type.shape, d_desc.layout)
    d_smem.store(d)
    fence_async_shared()
    tma.async_store(d_desc, [0, 0], d_smem)
    tma.store_wait(pendings=0, deps=[d_smem])


def small_mma(A, B, C, D, INSTR_SHAPE_N, LHS_IN_REG=False, num_warps=4):
    a_layout = gl.NVMMASharedLayout.get_default_for(A.shape, gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for(B.shape, gl.float16)
    cd_layout = gl.NVMMASharedLayout.get_default_for(C.shape, gl.float32)

    a_desc = TensorDescriptor.from_tensor(A, A.shape, a_layout)
    b_desc = TensorDescriptor.from_tensor(B, B.shape, b_layout)
    c_desc = TensorDescriptor.from_tensor(C, C.shape, cd_layout)
    d_desc = TensorDescriptor.from_tensor(D, D.shape, cd_layout)

    small_mma_kernel[(1, )](
        a_desc, b_desc, c_desc, d_desc,  #
        LHS_IN_REG, INSTR_SHAPE_N, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(64, 32, 32), (64, 256, 128)])
@pytest.mark.parametrize("LHS_IN_REG", [False, True])
@pytest.mark.parametrize("INSTR_SHAPE_N", [16, 64])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_hopper(), reason="Requires Hopper")
def test_small_mma(M, N, K, LHS_IN_REG, INSTR_SHAPE_N, num_warps):
    maxN = max(N // triton.cdiv(num_warps, triton.cdiv(M, 16)), 8)
    if INSTR_SHAPE_N > maxN:
        pytest.skip(f"INSTR_SHAPE_N={INSTR_SHAPE_N} is too large for M={M}, N={N}, num_warps={num_warps}")

    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.randn(M, N, device="cuda", dtype=torch.float32)
    D = torch.empty_like(C)
    small_mma(A, B, C, D, INSTR_SHAPE_N, LHS_IN_REG, num_warps)
    torch.testing.assert_close(A @ B + C, D, atol=1e-3, rtol=1e-1)
```

### 关键源码注释精译

| 代码片段 / 参数 | 原文注释中文精译 |
| :--- | :--- |
| `a_smem` / `b_smem` / `c_smem` | 分别加载形状为 `[M, K]`、`[K, N]` 与 `[M, N]` 的 $A$、$B$、$C$ 分块，通过单屏障 `bar` 统一等待三路 TMA 异步加载完成并失效屏障。 |
| `c_layout = gl.NVMMADistributedLayout(version=[3, 0], ...)` | MMA 指令形状是通过累加器 `c` 的布局传递的，因此 `c` **必须始终**具有 `NVMMADistributedLayout`（版本号 `[3, 0]` 对应 MMAv3 / Hopper WGMMA）。 |
| `a_reg_layout = gl.DotOperandLayout(operand_index=0, parent=c_layout, k_width=32 // bitwidth)` | 当左操作数 $A$ 通过寄存器传入时，必须使用绑定到 `c_layout` 的 `DotOperandLayout`，且 `k_width` 为每个 32 位寄存器沿 $K$ 维打包的元素数（FP16 时为 $32 / 16 = 2$）。 |
| `gl.static_assert(isinstance(..., gl.NVMMASharedLayout))` | 当操作数通过共享内存传入 WGMMA 时，必须采用 `NVMMASharedLayout`；而 TMA 同样要求使用 `NVMMASharedLayout`，二者天然对齐。 |
| `is_async=True` | 发射异步 WGMMA。注意 `is_async=False` 是默认值，它的全部作用只是在发射后立刻等待至 0 个未完成操作；本教程中我们始终显式使用 `is_async=True`。 |
| `use_acc=True` | 另一个重要标志位：当 `use_acc=False` 时，输入 `c` 会被忽略且累加器被隐式清零初始化，这是一种高效的累加器清零方式。 |
| `d = warpgroup_mma_wait(num_outstanding=0, deps=(d, ))` | 为确保编译器在 `warpgroup_mma`、等待操作以及后续使用结果之间维持正确的数据依赖顺序，必须将 `warpgroup_mma` 的返回值通过 `deps` 参数串接进 `warpgroup_mma_wait`，并继续使用 `warpgroup_mma_wait` 返回的新 SSA 值。此处等待未完成数为 0，表明 WGMMA 已彻底执行完毕。 |

---

## 基准测试：WGMMA 控制旋钮的性能影响

下面我们考察 `LHS_IN_REG` 与 `INSTR_SHAPE_N` 两个控制旋钮对单块 WGMMA（$M=64, N=128, K=128, \text{num\_warps}=4$）执行延迟的影响。

```python
if __name__ == "__main__":
    print("Benchmarking WGMMA")
    print("==================")
    M, N, K = 64, 128, 128
    num_warps = 4
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.randn(M, N, device="cuda", dtype=torch.float32)
    D = torch.empty_like(C)

    print("LHS_IN_REG INSTR_SHAPE_N time (us)")
    for LHS_IN_REG, INSTR_SHAPE_N in itertools.product([False, True], [16, 32, 64, 128]):
        fn = lambda: small_mma(A, B, C, D, INSTR_SHAPE_N, LHS_IN_REG, num_warps)
        ms = triton.testing.do_bench(fn)
        print(f"{LHS_IN_REG!s:>10} {INSTR_SHAPE_N:>13} {ms*1000:>9.2f}")
    print()
```

### 官方实测结果

| `LHS_IN_REG` | `INSTR_SHAPE_N` | 耗时（$\mu\text{s}$） |
| :---: | :---: | :---: |
| `False` | `16` | `9.47` |
| `False` | `32` | `8.48` |
| `False` | `64` | `8.32` |
| `False` | `128` | `8.32` |
| `True` | `16` | `9.32` |
| `True` | `32` | `8.60` |
| `True` | `64` | `8.37` |
| `True` | `128` | `8.36` |

**结果分析**：
- 选取尽可能大的 `N`（`INSTR_SHAPE_N`）能获得最佳性能，因为单条 `wgmma.mma_async` 指令一次可处理更多数据，摊薄指令发射与同步开销；
- 在本例中，将左操作数 $A$ 放入寄存器（`LHS_IN_REG=True`）略慢，是因为数据原本在共享内存中，我们不得不额外发起一次从共享内存到寄存器的加载；
- **反之**，如果数据原本就已经计算好并驻留在寄存器中（例如融合算子前驱输出、FlashAttention 中的概率矩阵 $P = \text{softmax}(QK^\top)$），则直接以寄存器操作数传入 WGMMA 会比先写回共享内存再读取更快。

---

## 基于 WGMMA 的分块矩阵乘法（Blocked Matmul）

正如 `warpgroup_mma` 内部由多条 `wgmma.mma_async` 指令平铺覆盖整个 Block 尺寸一样，我们也可以在更高层级对 `warpgroup_mma` 进行分块平铺以完成大规模矩阵乘法：在每个内核实例（Program）内部沿 $K$ 维循环累加，并用二维网格的多个 Program 覆盖完整的 $(M, N)$ 输出矩阵。这就构成了经典的分块矩阵乘法（Blocked Matmul）实现。

下面我们首先使用 `@gluon.constexpr_function` 定义三个编译期布局推导辅助函数（允许在 Gluon 的 `constexpr` 上下文中直接调用），随后实现 `blocked_matmul_kernel`（支持 `TRANSPOSE_B` 零拷贝转置视图）、宿主机封装 `blocked_matmul` 与单元测试 `test_blocked_matmul`。

```python
# This decorator allows us to invoke the function from a Gluon constexpr.
@gluon.constexpr_function
def get_warps_per_cta(BLOCK_M, BLOCK_N, num_warps):
    warps_per_cta = [4, 1]
    m = 16
    # Tile the atom until we have enough warps.
    while warps_per_cta[0] * warps_per_cta[1] != num_warps:
        # Tile along M only if it would not cause broadcasting.
        if BLOCK_M > m * warps_per_cta[0]:
            warps_per_cta[0] *= 2
        else:
            warps_per_cta[1] *= 2
    return warps_per_cta


@gluon.constexpr_function
def get_instr_shape_n(BLOCK_M, BLOCK_N, num_warps):
    m = 16
    mReps = triton.cdiv(BLOCK_M, m)
    nReps = triton.cdiv(num_warps, mReps)
    maxN = max(BLOCK_N // nReps, 8)
    n = 256
    while n > maxN or BLOCK_N % n != 0:
        n -= 8
    assert n >= 8, "expected to find a valid n"
    return n


@gluon.constexpr_function
def pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps):
    m = 16
    k = 256 // dtype.primitive_bitwidth
    n = get_instr_shape_n(BLOCK_M, BLOCK_N, num_warps)
    warps_per_cta = get_warps_per_cta(BLOCK_M, BLOCK_N, num_warps)
    return gl.NVMMADistributedLayout(
        version=[3, 0],
        warps_per_cta=warps_per_cta,
        instr_shape=[m, n, k],
    )


@gluon.jit
def blocked_matmul_kernel(a_desc, b_desc, c_desc,  #
                          TRANSPOSE_B: gl.constexpr, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    a_smem = gl.allocate_shared_memory(dtype, a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(dtype, b_desc.block_type.shape, b_desc.layout)

    # The block of C this program is processing is (pid_m, pid_n).
    pid_m = gl.program_id(axis=0)
    pid_n = gl.program_id(axis=1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    # Determine the WGMMA layout.
    mma_layout: gl.constexpr = pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps)
    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=mma_layout)

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    phase = 0

    for k in range(0, K, BLOCK_K):
        # Load tiles of A and B.
        mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, k], bar, a_smem)
        if TRANSPOSE_B:
            tma.async_load(b_desc, [off_n, k], bar, b_smem)
        else:
            tma.async_load(b_desc, [k, off_n], bar, b_smem)
        mbarrier.wait(bar, phase=phase)
        phase ^= 1  # toggle the parity phase between 0 and 1

        # We can transpose B by creating a transposed view over tile of B in
        # shared memory. This forwards the transposition to WGMMA, which handles
        # it for us.
        if TRANSPOSE_B:
            b = b_smem.permute((1, 0))
        else:
            b = b_smem

        acc = warpgroup_mma(a_smem, b, acc, is_async=True)
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc, ))

    mbarrier.invalidate(bar)

    # Downcast accumulator and store tile of C.
    c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
    c_smem.store(acc.to(dtype))
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], c_smem)
    tma.store_wait(pendings=0, deps=[c_smem])


def blocked_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, TRANSPOSE_B, num_warps):
    M, N = C.shape

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)

    B_BLOCK_SHAPE = [BLOCK_N, BLOCK_K] if TRANSPOSE_B else [BLOCK_K, BLOCK_N]
    b_layout = gl.NVMMASharedLayout.get_default_for(B_BLOCK_SHAPE, gl.float16)
    b_desc = TensorDescriptor.from_tensor(B, B_BLOCK_SHAPE, b_layout)

    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    blocked_matmul_kernel[grid](a_desc, b_desc, c_desc, TRANSPOSE_B, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(208, 416, 304), (2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(64, 64, 64), (128, 128, 128)])
@pytest.mark.parametrize("TRANSPOSE_B", [False, True])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_hopper(), reason="Requires Hopper")
def test_blocked_matmul(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, TRANSPOSE_B, num_warps):
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn((N, K) if TRANSPOSE_B else (K, N), device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)

    blocked_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, TRANSPOSE_B, num_warps)

    C_ref = A @ (B.T if TRANSPOSE_B else B)
    torch.testing.assert_close(C_ref, C, rtol=1e-3, atol=1e-1)
```

### 源码关键设计说明

1. **`get_warps_per_cta` 无广播扩充原则**：从 `[4, 1]` 起步，仅在 `BLOCK_M > m * warps_per_cta[0]`（即不会引发沿 $M$ 维的数据广播复制）时沿 $M$ 维翻倍，否则沿 $N$ 维翻倍。
2. **奇偶相位翻转（`phase ^= 1`）**：在主循环中复用同一个 `mbarrier`，每次 `mbarrier.wait` 完成后通过异或 `1` 在 `0` 和 `1` 之间交替切换校验相位。
3. **零拷贝共享内存转置视图（`b_smem.permute((1, 0))`）**：当 `TRANSPOSE_B=True` 时，只需对共享内存中的 $B$ 分块创建一个转置视图即可；该转置信息会被直接传递到 WGMMA 硬件指令描述符中由 Tensor Core 硬件透明完成，无需任何额外的共享内存数据重排或寄存器搬运。

---

## 基于占用率（Occupancy）与资源约束的配置筛选及基线测试

现在我们可以对上述分块内核进行基线性能测试，但在此之前需要选择合理的分块尺寸。与其盲目对所有可能组合执行自动调优（Autotuning），我们可以先运用硬件体系结构原理大幅收窄搜索空间：

- **最大化 WGMMA 指令宽度 `n`**：由 $\text{maxN}$ 公式可知，要达到最大 $n = 256$ 需要 `BLOCK_N >= 256`；
- **利用多 CTA 占用率（Occupancy）隐藏停顿**：由于当前基线内核**尚未将 TMA 加载与 WGMMA 重叠执行**，我们希望每个 SM 上同时驻留超过 1 个 Program（即 $\text{occupancy} \ge 2$），这样当其中一个 Program 因等待 TMA 或 WGMMA 停顿时，SM 可以迅速切换执行另一个 Program。具体而言，每个 SM 的硬件资源（共享内存 228 KB、寄存器堆 64K 个 32 位寄存器）是有限的，内核的资源消耗决定了最大占用率；SM 通过其 Warp 调度器以 Warp 为粒度调度工作，能够在可运行 Warp 之间高效切换（机制类似于 CPU 的超线程技术）。

根据共享内存与寄存器上限，我们可以编写启发式函数 `find_configs` 来筛选满足目标占用率的配置（需注意这些属于经验法则，并不绝对保证总是命中全局最优分块尺寸）。

```python
def find_configs(occupancy, dtype, num_buffers=1):
    dtype_bytes = torch.tensor([], dtype=dtype).element_size()

    # Assume ~1 KB of smem used by mbarriers, compiler-generated code, etc.
    smem = 228 * 1024 // occupancy - 1024

    configs = []
    BLOCK_MNK = [32, 64, 128, 256]
    for BLOCK_M, BLOCK_N, BLOCK_K, num_warps in itertools.product(BLOCK_MNK, BLOCK_MNK, BLOCK_MNK, [4, 8]):
        # Assume ~16 regs per thread of baseline usage.
        regs = 64 * 1024 // occupancy - 16 * num_warps * 32

        a_smem = BLOCK_M * BLOCK_K * dtype_bytes
        b_smem = BLOCK_N * BLOCK_K * dtype_bytes
        acc_smem = BLOCK_M * BLOCK_N * dtype_bytes
        # SMEM for A and B does not coexist with C.
        if max((a_smem + b_smem) * num_buffers, acc_smem) > smem:
            continue

        # The accumulator is the only in-memory tensor in f32.
        acc_regs = BLOCK_M * BLOCK_N
        # Max regs per thread is 256. Being near this can also cause spills.
        if acc_regs // num_warps // 32 >= 256:
            continue
        if acc_regs > regs:
            continue

        instr_shape_n = get_instr_shape_n(BLOCK_M, BLOCK_N, num_warps)
        configs.append((BLOCK_M, BLOCK_N, BLOCK_K, num_warps, instr_shape_n, occupancy))

    def filter_configs(configs, instr_shape_n):
        max_n_configs = [cfg for cfg in configs if cfg[4] == instr_shape_n]
        # Filter for configs with the largest BLOCK_M * BLOCK_K.
        max_block_mk = max(cfg[0] * cfg[2] for cfg in max_n_configs)
        return [cfg for cfg in max_n_configs if cfg[0] * cfg[2] == max_block_mk]

    top_instr_shape_n = sorted({cfg[4] for cfg in configs}, reverse=True)
    result_configs = filter_configs(configs, top_instr_shape_n[0])
    if len(top_instr_shape_n) > 1:
        result_configs += filter_configs(configs, top_instr_shape_n[1])
    return result_configs


if __name__ == "__main__":
    print("Benchmarking selected configs")
    print("=============================")
    # Just in case, check occupancy 1 configs.
    configs = find_configs(occupancy=1, dtype=torch.float16)
    configs += find_configs(occupancy=2, dtype=torch.float16)
    # Benchmark the configs over a large matmul. Keep in mind that the best
    # hyperparameters can depend on the matmul shapes.
    M, N, K = 8192, 8192, 16 * 1024
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)
    print("BLOCK_M BLOCK_N BLOCK_K num_warps instr_shape_n occupancy time (ms) tflops/s")
    for BLOCK_M, BLOCK_N, BLOCK_K, num_warps, instr_shape_n, occupancy in configs:
        fn = lambda: blocked_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, False, num_warps)
        ms = triton.testing.do_bench(fn)
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"{BLOCK_M:>7} {BLOCK_N:>7} {BLOCK_K:>7} {num_warps:>9} {instr_shape_n:>13} "
              f"{occupancy:>9} {ms:>9.2f} {tflops_per_sec:>8.2f}")
    print()
```

### 基线分块 GEMM 官方实测结果（$M=8192, N=8192, K=16384$，FP16）

| `BLOCK_M` | `BLOCK_N` | `BLOCK_K` | `num_warps` | `instr_shape_n` | `occupancy` | 耗时（ms） | 算力（TFLOPS/s） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `128` | `256` | `256` | `8` | `256` | `1` | `5.34` | `412.14` |
| `256` | `128` | `256` | `8` | `128` | `1` | `5.67` | `387.74` |
| **`64`** | **`256`** | **`128`** | **`4`** | **`256`** | **`2`** | **`4.64`** | **`474.03`** |
| `64` | `128` | `256` | `4` | `128` | `2` | `6.18` | `355.60` |
| `128` | `128` | `128` | `4` | `128` | `2` | `4.98` | `441.88` |
| `128` | `128` | `128` | `8` | `128` | `2` | `5.79` | `380.08` |

在以上受限的超参数样本集中，“保持 `occupancy = 2` 且 `BLOCK_N = 256`（`instr_shape_n = 256`）表现最优”的假设得到了验证，达到 **474.03 TFLOPS/s**。对全部超参数空间进行完整 Autotuning 留作读者练习。

---

## 流水线化 WGMMA（`blocked_matmul_pipelined_kernel`）

466~474 TFLOPS 是一个不错的起点，然而我们至今既没有利用 WGMMA 的**异步执行能力**，也尚未像前序教程那样对 TMA 加载进行流水线编排。

为了聚焦核心机制，这里我们先保持 TMA 加载本身是同步等待的，集中精力实现 **WGMMA 的异步流水线化**。为此，我们需要对操作数 $A$ 与 $B$ 进行**双缓冲（Double-Buffering）**：因为当 WGMMA 正在后台读取前一组缓冲区中的数据时，下一轮循环的 TMA 加载将并发写入另一组缓冲区。

```python
@gluon.jit
def blocked_matmul_pipelined_kernel(a_desc, b_desc, c_desc, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    # Allocate 2 buffers for each A and B.
    a_smem = gl.allocate_shared_memory(dtype, [2] + a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(dtype, [2] + b_desc.block_type.shape, b_desc.layout)
    index = 0

    pid_m = gl.program_id(axis=0)
    pid_n = gl.program_id(axis=1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    mma_layout: gl.constexpr = pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps)
    acc = warpgroup_mma_init(gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=mma_layout))

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    phase = 0

    for k in range(0, K, BLOCK_K):
        a = a_smem.index(index)
        b = b_smem.index(index)

        mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, k], bar, a)
        tma.async_load(b_desc, [k, off_n], bar, b)
        mbarrier.wait(bar, phase=phase)
        phase ^= 1

        # Since `warpgroup_mma_wait` is a no-op when there are no WGMMAs in
        # flight, we can overlap the WGMMA by waiting first, then issuing the
        # async WGMMA.
        acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc, ))
        acc = warpgroup_mma(a, b, acc, is_async=True)

        # Move to the next buffer. The TMA load will start while the WGMMA is
        # still running.
        index ^= 1

    # Wait for the last WGMMA to complete.
    acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc, ))

    mbarrier.invalidate(bar)

    c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
    c_smem.store(acc.to(dtype))
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], c_smem)
    tma.store_wait(pendings=0, deps=[c_smem])


def blocked_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_warps):
    M, N = C.shape

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    blocked_matmul_pipelined_kernel[grid](a_desc, b_desc, c_desc, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(208, 416, 304), (2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(64, 64, 64), (128, 128, 128)])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_hopper(), reason="Requires Hopper")
def test_blocked_matmul_pipelined(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps):

    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)

    blocked_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_warps)
    torch.testing.assert_close(A @ B, C, rtol=1e-3, atol=1e-1)
```

### 流水线内核关键注释精译

1. **双缓冲分配（`[2] + block_type.shape`）**：为 $A$ 与 $B$ 各分配 2 个共享内存槽位，并通过 `a_smem.index(index)` 与 `index ^= 1` 在槽位 `0` 和 `1` 之间交替切换。
2. **异步累加器初始化（`warpgroup_mma_init`）**：将初始全零累加器包装为异步累加器句柄，以便在循环体首尾与 `warpgroup_mma_wait` / `warpgroup_mma` 类型一致地传递。
3. **先等后发（Wait-then-Issue）实现重叠**：由于当没有在途 WGMMA 时，`warpgroup_mma_wait` 是一个空操作（No-op），因此我们在循环体内**先调用 `warpgroup_mma_wait(0)` 等待上一轮的 WGMMA 完成，再发射本轮异步 `warpgroup_mma`**，随后立刻翻转 `index ^= 1` 进入下一轮循环发起 TMA 加载——此时本轮 WGMMA 仍在后台运行，从而与下一轮 TMA 加载并行重叠。
4. **循环尾声排空**：跳出 $K$ 循环后，必须再调用一次 `warpgroup_mma_wait(num_outstanding=0, deps=(acc, ))`，确保最后一次 WGMMA 执行彻底完成，方可读取 `acc` 执行类型转换与 TMA 写回。

---

## 双缓冲配置重调与流水线性能基准

引入双缓冲后，我们需要重新搜索配置集合，并沿用相似的硬件资源约束原则进行剪枝。我们原先在单缓冲下表现最优的配置（`BLOCK_M=64, BLOCK_N=256, BLOCK_K=128`）在双缓冲模式下需要消耗 **160 KB 共享内存**（$2 \times (64 \times 128 + 256 \times 128) \times 2\text{ B} = 160\text{ KB}$）——这超过了 `occupancy = 2` 时单 Program 可分配的共享内存上限，被迫退化为 `occupancy = 1`，同时白白浪费了剩余的 68 KB 共享内存。因此，最优内核很可能会适当缩小 `BLOCK_N` 以保住 `occupancy = 2`。

```python
if __name__ == "__main__":
    print("Benchmarking pipelined matmul")
    print("=============================")
    configs = find_configs(occupancy=1, dtype=torch.float16, num_buffers=2)
    configs += find_configs(occupancy=2, dtype=torch.float16, num_buffers=2)
    # Add our previous best config since it doesn't get selected.
    configs.append([64, 256, 128, 4, 256, 2])

    print("BLOCK_M BLOCK_N BLOCK_K num_warps instr_shape_n occupancy time (ms) tflops/s")
    for BLOCK_M, BLOCK_N, BLOCK_K, num_warps, instr_shape_n, occupancy in configs:
        fn = lambda: blocked_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_warps)
        ms = triton.testing.do_bench(fn)
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"{BLOCK_M:>7} {BLOCK_N:>7} {BLOCK_K:>7} {num_warps:>9} {instr_shape_n:>13} "
              f"{occupancy:>9} {ms:>9.2f} {tflops_per_sec:>8.2f}")
    print()
```

### 流水线化 WGMMA 官方实测结果

| `BLOCK_M` | `BLOCK_N` | `BLOCK_K` | `num_warps` | `instr_shape_n` | 配置表标称 `occupancy` | 耗时（ms） | 算力（TFLOPS/s） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `128` | `256` | `128` | `8` | `256` | `1` | `5.16` | `426.06` |
| `256` | `128` | `128` | `8` | `128` | `1` | `5.70` | `385.85` |
| `64` | `256` | `64` | `4` | `256` | `2` | `5.27` | `417.50` |
| `64` | `128` | `128` | `4` | `128` | `2` | `5.71` | `384.98` |
| **`128`** | **`128`** | **`64`** | **`4`** | **`128`** | **`2`** | **`4.44`** | **`495.31`** |
| `128` | `128` | `64` | `8` | `128` | `2` | `4.92` | `446.81` |
| `64` | `256` | `128` | `4` | `256` | `2`（实际因 160 KB 退化为 1） | `6.05` | `363.36` |

**结果与结论**：
- 实测结果印证了上述分析：最佳配置落在了 `BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=4, instr_shape_n=128, occupancy=2`，吞吐提升至 **495.31 TFLOPS/s**；
- 与此同时，原先单缓冲下的冠军配置（`64 × 256 × 128`）在双缓冲下性能骤降超过 **100 TFLOPS**（从 474.03 跌至 363.36 TFLOPS/s）；
- 仅对 WGMMA 进行流水线化就带来了约 **5%** 的整体加速，但前提是必须同步重新调优超参数；
- 将 **异步 TMA 加载** 与 **异步 WGMMA** 双向同时流水线化留作读者进阶练习。

---

## 本教程核心要点（Main Takeaways）

1. **Hopper 专属块级指令**：WGMMA 是 Hopper 架构特有的指令，由整个 Warpgroup（至少 4 个 Warp）协同执行块级（Block-Level）矩阵乘累加。
2. **异步执行与重叠**：WGMMA 是异步指令，可与 TMA 数据搬运或其他运算操作重叠执行。
3. **严格的布局约束**：WGMMA 对输入输出布局有严格要求（累加器须为 `NVMMADistributedLayout`，SMEM 操作数须为 `NVMMASharedLayout`，寄存器左操作数须为 `DotOperandLayout`，且受 `instr_shape` 与 `warps_per_cta` 约束）。
4. **左操作数双栖支持**：左操作数 $A$ 既可以来自共享内存（SS 模式），也可以直接来自寄存器（RS 模式）。
5. **原生硬件转置支持**：WGMMA 原生支持转置输入，我们在 Gluon 中只需对共享内存张量创建转置视图（`permute((1, 0))`）即可零开销透传给硬件。
6. **流水线带来重叠收益**：将 WGMMA 流水线化能够实现计算与访存重叠，进而提升有效算力。
7. **超参数协同调优至关重要**：改变流水线缓冲深度会显著改变 SMEM 占用与 SM Occupancy，必须针对新架构约束重新调优分块尺寸。
