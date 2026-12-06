本教程介绍在 NVIDIA Blackwell GPU 上与第五代 Tensor Core（The 5th Generation TensorCore™）交互的核心 API。Blackwell Tensor Core 引入了一个全新的片上存储空间——**张量内存（Tensor Memory，简称 TMEM）**，所有异步 MMA 指令都必须通过 TMEM 来完成交互。

在本教程中，我们将系统讲解如何分配与读写 Tensor Memory，演示如何使用 `tcgen05` 系列异步 MMA 指令，构建一个简洁的分块矩阵乘法（Blocked Matmul）内核以展示这些 API 的工程用法，并给出一个通过软件流水线（Software Pipelining）编排异步 MMA 与 TMA 加载的完整示例。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/06-tcgen05.py`，完整保留全部 665 行可运行代码与官方注释，并对所有文档字符串、原理阐述、API 约束与基准测试结果进行逐段中文精译与结构化整理。

---

## 环境依赖与 Blackwell 架构检测

我们首先导入 Gluon 编译器装饰器、语言原语以及 Hopper TMA 描述符和 Blackwell 专属原语（`TensorMemoryLayout`、`allocate_tensor_memory`、`tma`、`mbarrier`、`tcgen05_mma`、`tcgen05_commit`、`fence_async_shared`），并通过设备计算能力（Compute Capability 主版本号为 `10`，即 SM100）验证当前运行环境是否为 Blackwell GPU。

```python
import itertools
import pytest
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tma,
    mbarrier,
    tcgen05_mma,
    tcgen05_commit,
    fence_async_shared,
)


def is_blackwell():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] == 10


if __name__ == "__main__" and not is_blackwell():
    raise RuntimeError("This tutorial requires a Blackwell NVIDIA GPU")
```

---

## Tensor Memory（TMEM）架构模型与布局规范

### TMEM 的硬件组织与访问约束

Tensor Memory（TMEM）是每个 SM（Streaming Multiprocessor）私有的二维片上存储空间，物理上组织为 **128 行 × 512 列**的 32-bit 存储单元（Cell）。访问 Tensor Memory 的速度显著快于共享内存（Shared Memory，SMEM），但同时存在若干严格的硬件与编程模型限制：

- **Warp 级行访问权限**：每个 Warp 只能依据自身的 Warp ID 访问 Tensor Memory 中的固定 **32 行**；因此，必须由一个完整的 Warp Group（4 个 Warp）协同访问全部 128 行。
- **按列粒度分配**：Tensor Memory 按**列数（Number of Columns）**进行分配，分配大小必须为 $[32, 512]$ 区间内的 2 的幂次（即 $32, 64, 128, 256, 512$）。
- **Gluon Warp 数量限制**：在 Gluon 中，执行 Tensor Memory 加载（Load）与存储（Store）操作的内核要求配置为 **4 个或 8 个 Warp**。
- **二维张量限制**：在 Gluon 中，仅支持对 **2D 张量**执行 Tensor Memory 的加载与存储操作。
- **SMEM → TMEM 异步拷贝**：硬件层面支持将数据从共享内存异步拷贝至 Tensor Memory（即 `tcgen05.cp`），但在本教程对应的 Gluon 版本中尚未暴露该 API。

存储在 Tensor Memory 中的数据与共享内存一样具有**布局（Layout）**属性。受限于 Tensor Memory 的硬件访问规则，写入或读取 Tensor Memory 的张量在寄存器中的布局（Register Layout）会受到对应 Tensor Memory 布局的严格约束。

关于 Tensor Memory 还有以下几条关键补充说明：

- **本质上是额外的寄存器堆**：注意到 $128 \times 512 = 64\text{K}$ 个 32-bit 存储单元（即 256 KB），其总容量与单个 SM 的寄存器堆（SM Register File）完全相同。
- **可独立于 MMA 指令使用**：Tensor Memory 并不绑定于 MMA 指令；在满足布局限制的前提下，它可以替代共享内存用于在片上传输或暂存数据。
- **动态分配与阻塞语义**：Tensor Memory 在 SM 上是**动态分配**的。因此，尽管 TMEM 的申请量不会在静态发射阶段直接决定线程块占用率（Occupancy），但当 SM 上剩余可用 TMEM 不足时，分配指令会发生阻塞（Block），直至其他线程块释放出足够列数。

### `TensorMemoryLayout` 与寄存器布局约束

Tensor Memory 布局将数据组织为二维分块（2D Blocks）：

```python
TensorMemoryLayout(
    block=(blockM, blockN),
    unpacked=True,
)
```

张量被划分为形状为 $(\text{blockM}, \text{blockN})$ 的块，具体参数规范如下：

- `blockM` 必须为 **64** 或 **128**；
- `blockN` 必须为 $[1, 256]$ 区间内的 2 的幂次；
- 对于位宽小于 32 bit 的数据类型（例如 FP16、FP8），如果设置 `unpacked=False`（在实际 API 中等价于列步长 `col_stride=1` 的紧致打包模式），则可以将多个元素打包（Pack）进同一个 32-bit 存储单元；此时要求 `blockN` 至少为 `32 // bitwidth`（相应地，不打包模式在代码中通过 `col_stride = 32 // bitwidth` 指定）；
- **注意 `blockM=64` 的多块打包行为**：当 `blockM=64` 时，包含多个分块的张量会在 TMEM 中被重新打包以充分利用全部 128 行，这会使 TMEM 描述符的切片（Slicing）变得复杂。

底层的 `tcgen05.st` 与 `tcgen05.ld` 是 **Warp 级指令**，它们以特定的访存模式（Atom）访问 TMEM。结合每个 Warp 只能寻址 32 行的硬件限制，这直接决定了访问 TMEM 时所必需的寄存器布局约束。部分 Tensor Memory 布局支持多种寄存器布局，不同的寄存器布局会影响编译器选择的访存原子（Atom）。本教程统一采用 **`32x32b` 原子**：即 Warp 内的每条线程通道（Lane）负责加载或存储 TMEM 中的 1 行。

### TMEM 分配与读写最小示例：`tmem_example_kernel`

```python
@gluon.jit
def tmem_example_kernel(in_ptr, out_ptr, M: gl.constexpr, N: gl.constexpr, num_warps: gl.constexpr):
    global_memory_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, num_warps], [1, 0])

    offs_m = gl.arange(0, M, gl.SliceLayout(1, global_memory_layout))
    offs_n = gl.arange(0, N, gl.SliceLayout(0, global_memory_layout))
    offs = offs_m[:, None] * N + offs_n[None, :]

    input = gl.load(in_ptr + offs)

    # Allocate some tensor memory.
    tmem_layout: gl.constexpr = TensorMemoryLayout(
        block=(64, 64),
        col_stride=32 // in_ptr.dtype.element_ty.primitive_bitwidth,
    )

    tmem = allocate_tensor_memory(
        element_ty=in_ptr.dtype.element_ty,
        shape=[M, N],
        layout=tmem_layout,
    )

    # Get the register layout needed to access the tensor memory from the descriptor.
    tmem_reg_layout: gl.constexpr = tmem.get_reg_layout()

    input = gl.convert_layout(input, tmem_reg_layout)
    tmem.store(input)
    output = tmem.load()
    output = gl.convert_layout(output, global_memory_layout)

    gl.store(out_ptr + offs, output)


@pytest.mark.parametrize("M", [64, 128, 256])
@pytest.mark.parametrize("N", [64, 128])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_tmem_example_kernel(M, N, num_warps):
    input = torch.randn(M, N, dtype=torch.float32, device="cuda")
    output = torch.empty_like(input)

    tmem_example_kernel[(1, )](input, output, M, N, num_warps=num_warps)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

#### 代码关键点解析

| 代码语句 | 中文注释与工程语义 |
| :--- | :--- |
| `tmem_layout = TensorMemoryLayout(block=(64, 64), col_stride=32 // ...)` | 定义 2D TMEM 布局。对 `float32` 而言 `primitive_bitwidth=32`，故 `col_stride=1`；若用于 16-bit 类型，`col_stride=2` 表示非打包布局（每个元素独占 1 个 32-bit cell）。 |
| `tmem = allocate_tensor_memory(element_ty=..., shape=[M, N], layout=tmem_layout)` | 在当前 SM 动态分配一块形状为 `[M, N]` 的 TMEM 描述符句柄。 |
| `tmem_reg_layout = tmem.get_reg_layout()` | 直接从 TMEM 描述符推导读写该 TMEM 所需的合法寄存器布局，避免手工拼装容易出错的布局参数。 |
| `gl.convert_layout(input, tmem_reg_layout)` → `tmem.store(input)` → `tmem.load()` | 必须先将寄存器张量转换为 `tmem_reg_layout` 才能写入 TMEM；`tmem.load()` 返回的张量同样处于 `tmem_reg_layout`，写回全局内存前再转换回合并访存友好的 `global_memory_layout`。 |

---

## 单分块异步 MMA 最小实践：`small_mma_kernel`

接下来，我们通过一个以网格大小 `(1, )` 启动的极简内核 `small_mma_kernel`，演示如何在小规模张量上结合 TMEM、TMA 与 `mbarrier` 执行第五代 Tensor Core 异步矩阵乘加运算 $D = A \times B + C$。

在阅读代码前，先梳理代码中注释阐述的核心硬件协议与 API 规范：

1. **禁止跨 TMA 与 `tcgen05_mma` 直接复用 `mbarrier`**：将同一个 `mbarrier` 同时复用于 TMA 传输和 `tcgen05_mma` 完成追踪会导致**未定义行为（Undefined Behavior）**。必须为两者分配独立的 `mbarrier`，或者在切换用途前先执行 `mbarrier.invalidate(bar)` 再调用 `mbarrier.init(bar, count=1)` 重新初始化。
2. **操作数存储空间约束**：
   - **累加器（Accumulator）**：必须位于 **TMEM** 中；
   - **左操作数（LHS，即矩阵 $A$）**：可位于 **SMEM** 或 **TMEM** 中（当位于 TMEM 且元素类型为 FP16 或 FP8 时，必须采用打包布局 `col_stride=1`）；
   - **右操作数（RHS，即矩阵 $B$）**：必须位于 **SMEM** 中；
   - 所有位于 SMEM 中的操作数均必须具备 `NVMMASharedLayout`。
3. **异步代理（Async Proxy）与内存屏障（`fence_async_shared`）**：
   - `tcgen05_mma` 是异步操作：在其完成之前，既不能读写累加器内存（TMEM），也不能覆写任何输入操作数内存（SMEM/TMEM）。
   - `tcgen05_mma` 通过**异步代理（Async Proxy）**读取共享内存：
     ```python
     b_smem.store(b)
     fence_async_shared()
     tcgen05_mma(a, b_smem, acc_tmem)
     ```
     在通用代理的共享内存写入（`b_smem.store`）与 `tcgen05_mma` 之间**必须**插入 `fence_async_shared()` 以确保访问序；反之，`tcgen05_mma` 的完成信号已经隐含其对共享内存的读取全部结束，因此在 `mbarrier.wait` 返回后直接覆写共享内存输入**无需**额外插入 fence。
4. **基于 `mbarrier` 的完成追踪（`tcgen05_commit`）**：
   - `tcgen05_mma` 的完成状态通过 `mbarrier` 追踪。对某个 `mbarrier` 调用 `tcgen05_commit(bar)` 后，当所有**此前发射**的 `tcgen05_mma` 操作全部完成时，硬件会自动向该 `mbarrier` 触发一次 arrive（到达信号）。关于 `mbarrier` 机制的更多细节可参阅 `04-tma.py`。
   - 触发 commit 有两种等价写法：（a）显式调用 `tcgen05_commit(bar)`；（b）直接向 `tcgen05_mma` 传入 `mbarriers=[bar], mbarrier_preds=[True]`，其中 `mbarrier_preds` 还支持条件提交（Conditional Commit）。
5. **指令形状与 `blockM=64` 限制**：
   - 单次 `tcgen05_mma` 调用在底层由多条异步 MMA 指令组成，每条指令的形状由 TMEM 布局决定；通常选择更大的指令形状能获得更高的硬件吞吐。
   - **重要限制**：`tcgen05_mma` 仅在张量只包含 **1 个分块**时才支持 `blockM=64`（多块情况下需采用 `blockM=128`）。
6. **高效清零标志 `use_acc`**：
   - 当传入 `use_acc=False` 时，硬件会直接忽略 TMEM 中累加器的当前值（不读取旧值），这是在迭代首步对累加器零初始化的最高效方式。

```python
@gluon.jit
def small_mma_kernel(a_desc, b_desc, c_desc, d_desc, tmem_block: gl.constexpr,  #
                     LHS_IN_TMEM: gl.constexpr, USE_COMMIT: gl.constexpr, num_warps: gl.constexpr):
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

    # Re-using an mbarrier for TMAs and tcgen05_mma can lead to undefined
    # behaviour. Make sure to use a separate mbarrier or re-initialize it.
    mbarrier.invalidate(bar)
    mbarrier.init(bar, count=1)

    # The accumulator operand must be provided in TMEM. The LHS operand can be
    # provided in either SMEM or TMEM. The RHS operand must be provided in SMEM.
    # SMEM operands must have an NVMMASharedLayout.
    M: gl.constexpr = d_desc.block_type.shape[0]
    N: gl.constexpr = d_desc.block_type.shape[1]
    K: gl.constexpr = a_desc.block_type.shape[1]

    # Copy operands into TMEM.
    # TODO: Use `tcgen05.cp` when it is exposed in Gluon.
    acc_tmem_layout: gl.constexpr = TensorMemoryLayout(
        tmem_block,
        col_stride=32 // d_desc.dtype.primitive_bitwidth,
    )
    acc_tmem = allocate_tensor_memory(d_desc.dtype, [M, N], acc_tmem_layout)
    acc_reg_layout: gl.constexpr = acc_tmem.get_reg_layout()
    acc = c_smem.load(acc_reg_layout)
    acc_tmem.store(acc)

    if LHS_IN_TMEM:
        # When the LHS operand is fp16 or fp8, it is packed in TMEM.
        lhs_tmem_layout: gl.constexpr = TensorMemoryLayout(
            tmem_block,
            col_stride=1,
        )
        lhs_tmem = allocate_tensor_memory(a_desc.dtype, [M, K], lhs_tmem_layout)

        lhs_reg_layout: gl.constexpr = lhs_tmem.get_reg_layout()
        lhs = a_smem.load(lhs_reg_layout)
        lhs_tmem.store(lhs)
        a = lhs_tmem
    else:
        a = a_smem

    # tcgen05_mma is an asynchronous operation. Until the operation is complete,
    # we cannot read or write to the accumulator memory and we cannot write to
    # the operand memory. tcgen05_mma accesses shared memory through the async
    # proxy:
    #
    # ```python
    # b_smem.store(b)
    # fence_async_shared()
    # tcgen05_mma(a, b_smem, acc_tmem)
    # ```
    #
    # A fence is required between the shared store and tcgen05_mma to order
    # their shared memory accesses. Completion of the tcgen05_mma operation
    # implies its reads from shared memory are complete, thus it would be safe
    # to write to the shared memory inputs after waiting without a fence.
    #
    # Completion of tcgen05_mma operations is tracked with mbarriers. Invoking
    # tcgen05_commit on an mbarrier causes the mbarrier to be arrived on when
    # all previously issued tcgen05_mma operations have been completed. See
    # 04-tma.py for more details on how mbarriers work.
    #
    # To commit on an mbarrier, we can either explicitly invoke tcgen05_commit
    # or pass the mbarrier directly to tcgen05_mma. We can also conditionally
    # commit an mbarrier if necessary.
    #
    # tcgen05_mma is comprised of multiple async MMA instructions. The shape of
    # each instruction is determined by the TMEM layout. Selecting larger
    # instruction shapes generally results in better performance. Note that
    # tcgen05_mma only supports blockM=64 when there is 1 block.
    if USE_COMMIT:
        tcgen05_mma(a, b_smem, acc_tmem)
        tcgen05_commit(bar)
    else:
        tcgen05_mma(a, b_smem, acc_tmem, mbarriers=[bar], mbarrier_preds=[True])

    # Wait for the completion of the MMA.
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)

    # Another important flag to consider is `use_acc`. When `use_acc=False`, the
    # current value of the accumulator in TMEM is ignored. This is an efficient
    # way to zero the accumulator.

    d_smem = gl.allocate_shared_memory(d_desc.dtype, d_desc.block_type.shape, d_desc.layout)
    acc = acc_tmem.load()
    d_smem.store(acc)
    fence_async_shared()
    tma.async_store(d_desc, [0, 0], d_smem)
    tma.store_wait(pendings=0, deps=[d_smem])


def small_mma(A, B, C, D, tmem_block, LHS_IN_TMEM, USE_COMMIT, num_warps):
    a_layout = gl.NVMMASharedLayout.get_default_for(A.shape, gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for(B.shape, gl.float16)
    cd_layout = gl.NVMMASharedLayout.get_default_for(C.shape, gl.float32)

    a_desc = TensorDescriptor.from_tensor(A, A.shape, a_layout)
    b_desc = TensorDescriptor.from_tensor(B, B.shape, b_layout)
    c_desc = TensorDescriptor.from_tensor(C, C.shape, cd_layout)
    d_desc = TensorDescriptor.from_tensor(D, D.shape, cd_layout)

    small_mma_kernel[(1, )](
        a_desc, b_desc, c_desc, d_desc, tmem_block,  #
        LHS_IN_TMEM, USE_COMMIT, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(128, 128, 128), (64, 128, 128), (64, 256, 256), (256, 64, 64)])
@pytest.mark.parametrize("LHS_IN_TMEM", [False, True])
@pytest.mark.parametrize("USE_COMMIT", [False, True])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_small_mma(M, N, K, LHS_IN_TMEM, USE_COMMIT, num_warps):
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.randn(M, N, device="cuda", dtype=torch.float32)
    D = torch.empty_like(C)

    blockM = min(128, M)
    blockN = N

    small_mma(A, B, C, D, (blockM, blockN), LHS_IN_TMEM, USE_COMMIT, num_warps)
    torch.testing.assert_close(A @ B + C, D, atol=1e-3, rtol=1e-1)
```

---

## 分块矩阵乘法内核：`blocked_matmul_kernel` 与基准测试

现在我们使用 `tcgen05_mma` 构建一个标准的分块矩阵乘法（Blocked Matmul）内核。启动网格中的每个 Program 实例负责计算输出累加器矩阵 $C$ 的一个 `[BLOCK_M, BLOCK_N]` 分块。

### 内核设计与核心技巧

- **双 `mbarrier` 与奇偶相位翻转**：分别为 TMA 加载与 MMA 计算分配独立的 `tma_bar` 和 `mma_bar`，并在每轮 $K$ 维循环末尾通过 `phase ^= 1` 在 `0` 和 `1` 之间翻转相位（Parity Phase）。
- **零开销累加器初始化**：循环前设 `use_acc = False`，首轮执行 `tcgen05_mma` 时硬件直接覆盖写入而不读取未初始化的 TMEM 脏数据，随后置 `use_acc = True`。
- **零拷贝转置视图（`TRANSPOSE_B`）**：当矩阵 $B$ 按行主序存储为转置形态 `[N, K]` 时，TMA 按 `[BLOCK_N, BLOCK_K]` 形状加载至 `b_smem`，随后调用 `b = b_smem.permute((1, 0))` 构造一个逻辑转置视图直接传递给 `tcgen05_mma`，由 Tensor Core 硬件在读取阶段直接完成转置，无需任何数据重排拷贝。
- **尾声（Epilogue）精度转换与 TMA 写回**：循环结束后从 `acc_tmem` 读取 FP32 累加结果，降精度转换为 `dtype`（FP16）写入 `c_smem`，执行 `fence_async_shared()` 后由 `tma.async_store` 写回全局显存，最后 `tma.store_wait` 确保写出完成。

```python
@gluon.jit
def blocked_matmul_kernel(a_desc, b_desc, c_desc, TRANSPOSE_B: gl.constexpr, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    # The block of C this program is processing is (pid_m, pid_n).
    pid_m = gl.program_id(axis=0)
    pid_n = gl.program_id(axis=1)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    a_smem = gl.allocate_shared_memory(dtype, a_desc.block_type.shape, a_desc.layout)
    b_smem = gl.allocate_shared_memory(dtype, b_desc.block_type.shape, b_desc.layout)

    tma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(tma_bar, count=1)
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(mma_bar, count=1)
    phase = 0

    # Determine the TMEM layout.
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)

    # We can zero-initialize the accumulator by setting `use_acc=False` on the
    # first iteration.
    use_acc = False
    for k in range(0, K, BLOCK_K):
        mbarrier.expect(tma_bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, k], tma_bar, a_smem)
        tma.async_load(b_desc, [off_n, k] if TRANSPOSE_B else [k, off_n], tma_bar, b_smem)
        mbarrier.wait(tma_bar, phase=phase)

        # We can transpose B by creating a transposed view over tile of B in
        # shared memory. This forwards the transposition to tcgen05_mma, which
        # handles it for us.
        if TRANSPOSE_B:
            b = b_smem.permute((1, 0))
        else:
            b = b_smem

        # Issue and wait on the tcgen05_mma.
        tcgen05_mma(a_smem, b, acc_tmem, use_acc=use_acc)
        tcgen05_commit(mma_bar)
        mbarrier.wait(mma_bar, phase=phase)
        use_acc = True

        phase ^= 1  # toggle the parity phase between 0 and 1

    mbarrier.invalidate(tma_bar)
    mbarrier.invalidate(mma_bar)

    acc = acc_tmem.load()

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
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_blocked_matmul(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, TRANSPOSE_B, num_warps):
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn((N, K) if TRANSPOSE_B else (K, N), device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)

    blocked_matmul(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, TRANSPOSE_B, num_warps)

    C_ref = A @ (B.T if TRANSPOSE_B else B)
    torch.testing.assert_close(C_ref, C, rtol=1e-3, atol=1e-1)
```

### 非流水线版本性能基准测试

下面对 `blocked_matmul` 进行基准测试（矩阵规模 $M = 8192, N = 8192, K = 16384$，FP16）。关于超参数选择的通用讨论可参考上一篇教程 `05-wgmma.py`。针对 `tcgen05_mma` 有两条专属注意事项：

- **TMEM 利用率直接影响并发占用率（Occupancy）**；
- **`blockN = 128` 通常是性能最优的指令形状**。

此外，在我们的基准网格中固定了 `BLOCK_M == BLOCK_N`：若选择 `BLOCK_M != BLOCK_N`，会导致 $A$ 与 $B$ 其中一路的加载延迟明显长于另一路；若分别独立流水化尚可接受，但在当前内核中两者绑定在同一组同步路径上，因此对称尺寸更优。同时过滤掉共享内存占用超过 224 KB 的配置（`BLOCK_MN * BLOCK_K * 4 // 1024 > 224`）。

```python
if __name__ == "__main__":
    print("Benchmarking selected configs")
    print("=============================")
    M, N, K = 8192, 8192, 16 * 1024
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)

    print("BLOCK_M BLOCK_N BLOCK_K num_warps time (ms) tflops/s")
    configs = []
    # Picking BLOCK_M != BLOCK_N makes the latency of one load longer than the
    # other. This would be OK if we pipelined them separately, but in our kernel
    # we pipelined them together.
    for BLOCK_MN, BLOCK_K, num_warps in itertools.product([64, 128], [64, 128, 256], [4]):
        if (BLOCK_MN * BLOCK_K) * 4 // 1024 > 224:  # too much SMEM
            continue
        configs.append((BLOCK_MN, BLOCK_K, num_warps))

        fn = lambda: blocked_matmul(A, B, C, BLOCK_MN, BLOCK_MN, BLOCK_K, False, num_warps)
        # Increase warmup and rep to get more stable results.
        ms = triton.testing.do_bench(fn, warmup=100, rep=500)
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"{BLOCK_MN:>7} {BLOCK_MN:>7} {BLOCK_K:>7} {num_warps:>9} {ms:>9.2f} {tflops_per_sec:>8.2f}")
    print()
```

官方实测结果如下：

| `BLOCK_M` | `BLOCK_N` | `BLOCK_K` | `num_warps` | 耗时 (ms) | 吞吐 (TFLOPS/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 64 | 64 | 64 | 4 | 3.27 | 671.77 |
| 64 | 64 | 128 | 4 | 3.33 | 660.93 |
| 64 | 64 | 256 | 4 | 4.18 | 526.10 |
| 128 | 128 | 64 | 4 | 2.45 | 898.61 |
| **128** | **128** | **128** | **4** | **2.16** | **1019.46** |
| 128 | 128 | 256 | 4 | 3.91 | 563.13 |

仅仅是最基础、**完全未做软件流水线**的初次实现，在 `128×128×128` 配置下便已达到 **1020 TFLOPS** 的惊人算力。

---

## 隐式硬件流水线与双分块软件流水线：`blocked_matmul_pipelined_kernel`

### `tcgen05` 的隐式硬件保序规则

由于 `tcgen05_mma` 是异步执行的，我们可以将其与 TMA 加载重叠以消除 SM 空闲气泡。尽管指令本身异步执行，但 `tcgen05` 系列指令在硬件层面是**隐式流水化（Implicitly Pipelined）**的——只要满足以下任意一种组合，它们的执行顺序就由硬件严格保证：

1. 两条及以上具有**相同指令形状与相同累加器数据类型**的 `tcgen05_mma` 指令；
2. 一条 `tcgen05_mma` 指令后紧跟一条 `tcgen05_commit` 指令；
3. 一条 `tcgen05_cp` 指令后紧跟一条 `tcgen05_mma` 指令，反之亦然。

因此，两条连续发射的异步 MMA 指令之间**无需显式同步**。结合 `mbarrier` 的精确完成追踪机制，我们可以构建细粒度的软件流水线调度方案。

### 双分块交错调度（3:2 加载/计算比）

下面的流水线内核 `blocked_matmul_pipelined_kernel` 沿 $M$ 维度将一个 Program 负责的区域划分为上下两个分块（$U$ 表示上半块 upper tile，$V$ 表示下半块 lower tile），并共享同一份右矩阵分块 $B$，通过交替调度两个分块来实现软件流水线。

- **内存预算**：当 `BLOCK_M = BLOCK_N = BLOCK_K = 128` 且对全部输入（$U, V, B$）做双缓冲（Double Buffering）时，该内核总共使用 **192 KB** 共享内存（$3 \times 2 \times 128 \times 128 \times 2\text{ B} = 192\text{ KB}$），并在 TMEM 中分配两个独立累加器 `ub_tmem` 与 `vb_tmem`。
- **调度时间线**：
  ```text
  U1, B1, V1,
  U2, B2, V2,
  UB1, U3, VB1, B3, V3, ..., UB(N-2), UN, VB(N-2), BN, VN,
  UB(N-1), VB(N-1),
  UBN, VBN,
  UB epilogue, VB epilogue
  ```
- **3:2 载荷比与 `mbarrier` 复用**：每完成 2 次 MMA（$U \cdot B$ 与 $V \cdot B$）只需执行 3 次分块加载（$U, B, V$），达到 **3:2 的加载-计算比**；同时可以共用同一个 `load_ub_bar` 追踪 $U$ 和 $B$ 的 TMA 加载完成事件。

```python
@gluon.jit
def get_and_increment(counter):
    return counter % 2, counter // 2 & 1, counter + 1


# This pipelined kernel processes two blocks at the same time with software
# pipelining by juggling between them. The kernel partitions along M. The
# kernel expects BLOCK_M = BLOCK_N = 128 and double-buffers all inputs. If
# BLOCK_K is 128, this kernel will use 192 KB of SMEM.
#
# The schedule the kernel uses is:
#
#     U1, B1, V1,
#     U2, B2, V2,
#     UB1, U3, VB1, B3, V3, ..., UB(N-2), UN, VB(N-2), BN, VN
#     UB(N-1), VB(N-1)
#     UBN, VBN,
#     UB epilogue, VB epilogue
#
# This yields a 3:2 ratio of loads to MMAs. We can use the same mbarrier to
# track U and B loads.
@gluon.jit
def blocked_matmul_pipelined_kernel(a_desc, b_desc, c_desc, num_warps: gl.constexpr):
    BLOCK_M: gl.constexpr = c_desc.block_type.shape[0]
    BLOCK_N: gl.constexpr = c_desc.block_type.shape[1]
    BLOCK_K: gl.constexpr = a_desc.block_type.shape[1]
    dtype: gl.constexpr = a_desc.dtype
    K = a_desc.shape[1]

    pid_m = gl.program_id(axis=0)
    pid_n = gl.program_id(axis=1)
    off_m = pid_m * (2 * BLOCK_M)
    off_n = pid_n * BLOCK_N

    # u := upper tile, v := lower tile
    u_bufs = gl.allocate_shared_memory(dtype, [2] + a_desc.block_type.shape, a_desc.layout)
    v_bufs = gl.allocate_shared_memory(dtype, [2] + a_desc.block_type.shape, a_desc.layout)
    b_bufs = gl.allocate_shared_memory(dtype, [2] + b_desc.block_type.shape, b_desc.layout)

    # Use two accumulators!
    tmem_layout: gl.constexpr = TensorMemoryLayout([BLOCK_M, BLOCK_N], col_stride=1)
    ub_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)
    vb_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], tmem_layout)

    mma_ub_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mma_vb_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    load_ub_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    load_v_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(mma_ub_bars.index(i), count=1)
        mbarrier.init(mma_vb_bars.index(i), count=1)
        mbarrier.init(load_ub_bars.index(i), count=1)
        mbarrier.init(load_v_bars.index(i), count=1)

    load_counter = 0
    mma_counter = 0
    k = 0
    ub_acc = False
    vb_acc = False

    # U1, B1
    load_index, load_phase, load_counter = get_and_increment(load_counter)
    load_ub_bar = load_ub_bars.index(load_index)
    mbarrier.expect(load_ub_bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
    tma.async_load(a_desc, [off_m, k], load_ub_bar, u_bufs.index(load_index))
    tma.async_load(b_desc, [k, off_n], load_ub_bar, b_bufs.index(load_index))
    # V1
    load_v_bar = load_v_bars.index(load_index)
    mbarrier.expect(load_v_bar, a_desc.block_type.nbytes)
    tma.async_load(a_desc, [off_m + BLOCK_M, k], load_v_bar, v_bufs.index(load_index))
    k += BLOCK_K

    # U2, B2
    load_index, load_phase, load_counter = get_and_increment(load_counter)
    load_ub_bar = load_ub_bars.index(load_index)
    mbarrier.expect(load_ub_bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
    tma.async_load(a_desc, [off_m, k], load_ub_bar, u_bufs.index(load_index))
    tma.async_load(b_desc, [k, off_n], load_ub_bar, b_bufs.index(load_index))
    # V2
    load_v_bar = load_v_bars.index(load_index)
    mbarrier.expect(load_v_bar, a_desc.block_type.nbytes)
    tma.async_load(a_desc, [off_m + BLOCK_M, k], load_v_bar, v_bufs.index(load_index))
    k += BLOCK_K

    for _ in range(gl.cdiv(K, BLOCK_K) - 2):
        # wait Ui and Bi, UBi
        mma_index, mma_phase, mma_counter = get_and_increment(mma_counter)
        mbarrier.wait(load_ub_bars.index(mma_index), mma_phase)
        tcgen05_mma(u_bufs.index(mma_index), b_bufs.index(mma_index), ub_tmem, use_acc=ub_acc)
        tcgen05_commit(mma_ub_bars.index(mma_index))
        ub_acc = True
        # wait Vi, VBi
        mbarrier.wait(load_v_bars.index(mma_index), mma_phase)
        tcgen05_mma(v_bufs.index(mma_index), b_bufs.index(mma_index), vb_tmem, use_acc=vb_acc)
        tcgen05_commit(mma_vb_bars.index(mma_index))
        vb_acc = True

        # wait UBi, U(i+2)
        load_index, load_phase, load_counter = get_and_increment(load_counter)
        mbarrier.wait(mma_ub_bars.index(mma_index), mma_phase)
        load_ub_bar = load_ub_bars.index(load_index)
        mbarrier.expect(load_ub_bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m, k], load_ub_bar, u_bufs.index(load_index))

        # wait VBi, B(i+2), V(i+2)
        mbarrier.wait(mma_vb_bars.index(mma_index), mma_phase)
        tma.async_load(b_desc, [k, off_n], load_ub_bar, b_bufs.index(load_index))
        load_v_bar = load_v_bars.index(load_index)
        mbarrier.expect(load_v_bar, a_desc.block_type.nbytes)
        tma.async_load(a_desc, [off_m + BLOCK_M, k], load_v_bar, v_bufs.index(load_index))
        k += BLOCK_K

    mma_index, mma_phase, mma_counter = get_and_increment(mma_counter)
    ub_bar = mma_ub_bars.index(mma_index)
    vb_bar = mma_vb_bars.index(mma_index)
    epilogue_phase = mma_phase

    # wait U(N-1) and B(N-1), UB(N-1)
    mbarrier.wait(load_ub_bars.index(mma_index), mma_phase)
    tcgen05_mma(u_bufs.index(mma_index), b_bufs.index(mma_index), ub_tmem, use_acc=True)
    # wait V(N-1), VB(N-1)
    mbarrier.wait(load_v_bars.index(mma_index), mma_phase)
    tcgen05_mma(v_bufs.index(mma_index), b_bufs.index(mma_index), vb_tmem, use_acc=True)

    # Wait UN and BN, UBN
    mma_index, mma_phase, mma_counter = get_and_increment(mma_counter)
    mbarrier.wait(load_ub_bars.index(mma_index), mma_phase)
    tcgen05_mma(u_bufs.index(mma_index), b_bufs.index(mma_index), ub_tmem, use_acc=True)
    tcgen05_commit(ub_bar)
    # Wait VN and VBN
    mbarrier.wait(load_v_bars.index(mma_index), mma_phase)
    tcgen05_mma(v_bufs.index(mma_index), b_bufs.index(mma_index), vb_tmem, use_acc=True)
    tcgen05_commit(vb_bar)

    # Wait UBN, UB epilogue
    mbarrier.wait(ub_bar, epilogue_phase)
    c_smem = gl.allocate_shared_memory(dtype, c_desc.block_type.shape, c_desc.layout)
    ub = ub_tmem.load()
    c_smem.store(ub.to(dtype))
    fence_async_shared()
    tma.async_store(c_desc, [off_m, off_n], c_smem)

    # Wait VBN, VB epilogue
    mbarrier.wait(vb_bar, epilogue_phase)
    vb = vb_tmem.load()
    tma.store_wait(pendings=0, deps=[c_smem])
    c_smem.store(vb.to(dtype))
    fence_async_shared()
    tma.async_store(c_desc, [off_m + BLOCK_M, off_n], c_smem)
    tma.store_wait(pendings=0, deps=[c_smem])


def blocked_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_warps):
    M, N = C.shape

    a_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float16)
    b_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float16)
    c_layout = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_N], gl.float16)
    a_desc = TensorDescriptor.from_tensor(A, [BLOCK_M, BLOCK_K], a_layout)
    b_desc = TensorDescriptor.from_tensor(B, [BLOCK_K, BLOCK_N], b_layout)
    c_desc = TensorDescriptor.from_tensor(C, [BLOCK_M, BLOCK_N], c_layout)

    grid = (triton.cdiv(M, 2 * BLOCK_M), triton.cdiv(N, BLOCK_N))
    blocked_matmul_pipelined_kernel[grid](a_desc, b_desc, c_desc, num_warps=num_warps)


@pytest.mark.parametrize("M, N, K", [(208, 416, 304), (2000, 1000, 2000)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(64, 64, 64), (128, 128, 128)])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_blocked_matmul_pipelined(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps):

    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float16)

    blocked_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_warps)
    torch.testing.assert_close(A @ B, C, rtol=1e-3, atol=1e-1)


if __name__ == "__main__":
    print("Benchmarking pipelined matmul")
    print("=============================")
    print("BLOCK_M BLOCK_N BLOCK_K num_warps time (ms) tflops/s")
    # Since the kernel was designed with specific hyperparameters in mind, we
    # will only benchmark those.
    for BLOCK_M, BLOCK_N, BLOCK_K, num_warps in itertools.product([128], [128], [64, 128], [4, 8]):
        fn = lambda: blocked_matmul_pipelined(A, B, C, BLOCK_M, BLOCK_N, BLOCK_K, num_warps)
        ms = triton.testing.do_bench(fn, warmup=200, rep=1000)
        flops = 2 * M * N * K
        tflops_per_sec = flops * 1e-12 / (ms * 1e-3)
        print(f"{BLOCK_M:>7} {BLOCK_N:>7} {BLOCK_K:>7} {num_warps:>9} {ms:>9.2f} {tflops_per_sec:>8.2f}")
    print()
```

### 流水线版本性能实测与瓶颈分析

官方针对特定目标超参数组合测得的性能数据如下：

| `BLOCK_M` | `BLOCK_N` | `BLOCK_K` | `num_warps` | 耗时 (ms) | 吞吐 (TFLOPS/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 128 | 64 | 4 | 2.20 | 1000.51 |
| **128** | **128** | **64** | **8** | **1.97** | **1113.49** |
| 128 | 128 | 128 | 4 | 2.21 | 1040.27 |
| 128 | 128 | 128 | 8 | 2.17 | 1011.47 |

结合实测数据，官方总结了以下两点关键洞察：

1. **占用率（Occupancy）与调度余量**：在相同的 `128×128×128` 超参数下，软件流水线仅带来了温和的提速（`1019.46 → 1040.27 TFLOPS`）；但将 `BLOCK_K` 缩减至 `64` 后性能反而显著跃升至 **1113.49 TFLOPS**。原因是 `BLOCK_K=64` 使共享内存占用减半（从 192 KB 降至 96 KB），实现了 **2 倍 SM 占用率（2 CTAs/SM）**——这也反过来说明单 CTA 内的软件流水线调度本身仍有较大优化空间。
2. **`num_warps=8` 对尾声（Epilogue）的加速**：在 `BLOCK_K=64` 时，将 `num_warps` 从 4 增加到 8 带来了超过 11% 的吞吐提升（`1000.51 → 1113.49 TFLOPS`），这很可能归因于双累加器带来了更长的尾声阶段（需要处理双倍数据量的 TMEM 读取、FP32→FP16 转换与写回）。在后续教程中引入**Warp 特化（Warp Specialization）**之后，我们将看到它是一种比纯手动交错流水线高效得多的细粒度流水化方法。
