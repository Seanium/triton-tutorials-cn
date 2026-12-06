全局内存访问面临的核心瓶颈在于**寄存器压力（Register Pressure）**。对于每一条常规的全局内存加载或存储指令（`LDG.E` 或 `STG.E`），线程都需要计算 64 位内存地址、按需计算越界掩码（Mask），并将加载结果保存在寄存器文件中。向量化（Vectorization）虽然能够缓解部分寄存器压力，但无法从根本上消除这一问题。

在 NVIDIA Hopper 及更新一代 GPU 架构上，**TMA（Tensor Memory Accelerator，张量内存加速器）** 是一项专为全局内存中 $N$ 维数组寻址与搬运设计的硬件特性。TMA 以牺牲常规全局内存指令的任意寻址灵活性为代价，换取了更为紧凑的地址表达形式——**张量描述符（Tensor Descriptor）**。

同时，TMA 的内存事务由一条独立的硬件通路处理，称为**异步代理（Async Proxy）**。这种设计大幅提升了全局内存访问的吞吐性能，但也引入了额外一层的内存同步需求。

在本教程中，我们将系统学习如何在 Gluon 中使用 TMA、理解其带来显著性能提升的机制，并掌握如何基于 TMA 构建多级软件流水线（Pipelining）。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/04-tma.py`，完整保留全部可运行 Python/Gluon 代码，并对全部文档字符串、技术说明与源码注释进行逐段中文精译与结构化整理。

---

## 环境导入与架构检查

首先导入运行本教程所需的 PyTorch、Triton、Gluon 核心语言模块以及 Hopper 专用的 TMA 与 `mbarrier` 原语，同时通过 `importlib` 复用上一讲（`03-async-copy`）中的基准测试与吞吐率计算辅助函数。

```python
import pytest
import torch
import triton
import importlib
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import tma, mbarrier, fence_async_shared

# Re-use utilities from the previous tutorial.
t3 = importlib.import_module("03-async-copy")


def is_hopper_or_newer():
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "cuda" and torch.cuda.get_device_capability()[0] >= 9


if __name__ == "__main__" and not is_hopper_or_newer():
    raise RuntimeError("This tutorial requires Hopper or newer NVIDIA GPU")
```

### 关键导入与环境校验说明

| 符号 / 语句 | 原文注释中文精译与作用说明 |
| :--- | :--- |
| `TensorDescriptor` | 宿主机端（Host-side）张量描述符封装类，用于描述全局内存中 $N$ 维张量的基地址、形状、步长与共享内存布局。 |
| `tma` | Gluon Hopper 设备端 TMA 异步搬运原语命名空间，提供全局到共享内存异步加载（`tma.async_load`，对应 PTX 全局至共享内存张量异步拷贝）与共享到全局内存异步存储（`tma.async_store`，对应 PTX 共享至全局内存张量异步拷贝）以及存储等待 `tma.store_wait`。 |
| `mbarrier` | Gluon 设备端异步内存屏障原语命名空间，提供 `MBarrierLayout`、`init`、`expect`、`wait`、`arrive`、`invalidate` 等同步操作。 |
| `fence_async_shared` | 共享内存跨代理内存屏障，用于在通用代理（Generic Proxy）与异步代理（Async Proxy）之间建立严格的访存顺序。 |
| `t3 = importlib.import_module("03-async-copy")` | 复用上一篇教程 `03-async-copy` 中的辅助工具函数（如 `elementwise_add_pipelined` 与 `get_throughput`）。 |
| `is_hopper_or_newer()` | 检查当前激活后端是否为 CUDA 且计算能力主版本号 $\ge 9$（即 Hopper SM90 及更新架构）；若不满足则在主程序入口抛出 `RuntimeError`。 |

---

## 张量描述符与 1D TMA 异步拷贝

TMA 通过称为**张量描述符（Tensor Descriptor）**的对象来使用。张量描述符驻留在全局内存中，包含张量的形状（Shape）、步长（Strides）、基指针（Base Pointer）、共享内存布局（Layout）以及其他元数据信息。TMA 的读写本质上是异步的，因此我们需要使用 **`mbarrier`** 对象来对其进行同步。

使用 TMA 的内核以张量描述符作为内核参数，从而在设备端直接发起异步数据传输：

```python
@gluon.jit
def memcpy_1d_tma_kernel(in_desc, out_desc, XBLOCK: gl.constexpr):
    # We don't need to pass the tensor strides because they are stored in the
    # tensor descriptors
    pid = gl.program_id(0)

    # Each tensor descriptor contains a shared memory layout. Data is
    # transferred between global and shared memory according to that layout.
    smem_layout: gl.constexpr = in_desc.layout
    smem = gl.allocate_shared_memory(in_desc.dtype, [XBLOCK], smem_layout)

    # Completion of async TMA reads are tracked by mbarrier objects. These
    # are 64-bit objects that live in shared memory.
    #
    # An mbarrier is initialized with a count. Each time a mbarrier is
    # "arrived" on, the count is decremented. When the count reaches 0, the
    # current phase of the mbarrier is marked as complete and it moves to the
    # next phase. The mbarrier only tracks the state of the current and
    # previous phase. This is important, because if an mbarrier's phase races
    # too far ahead, its waiter will become out of sync.
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())

    # Completion of an async TMA arrives on an mbarrier once. Thus, initialize
    # the mbarrier with a count of 1 so its phase will complete when the TMA is
    # complete.
    mbarrier.init(bar, count=1)

    # Tensor descriptors have an associated block shape. Each TMA request will
    # copy one block of the tensor descriptor. The coordinates of the TMA
    # request are specified as offsets to the beginning of the block. Masking
    # of out-of-bounds reads and writes is handled automatically by TMAs, using
    # the shape specified on the tensor descriptor.
    gl.static_assert(in_desc.block_type == out_desc.block_type)
    gl.static_assert(in_desc.layout == out_desc.layout)

    # Track completion of the TMA read based on the number of bytes copied.
    # mbarrier.expect sets the number of outstanding bytes tracked by the
    # mbarrier. If we pass the barrier to the TMA copy, it will atomically
    # decrement the number of outstanding bytes as transactions complete. When
    # it reaches 0, the mbarrier is arrived on once.
    mbarrier.expect(bar, in_desc.block_type.nbytes)
    tma.async_load(in_desc, [pid * XBLOCK], bar, smem)

    # Wait for completion of the read. We query the completion state of the
    # mbarrier using the parity of the phase, i.e. either 0 or 1. mbarriers are
    # initialized to parity 1 complete, so we wait for parity 0.
    mbarrier.wait(bar, phase=0)

    # When we are done using the mbarrier, we need to invalidate it.
    mbarrier.invalidate(bar)

    # Since the TMA store reads from shared memory, we don't even need to load
    # the result into registers. We can just store the result directly.
    tma.async_store(out_desc, [pid * XBLOCK], smem)

    # Unlike TMA reads, the completion of TMA stores is tracked by commit
    # groups, just like async copies. Each async TMA store is implicitly
    # committed to an async store group. We can wait until there are at most
    # `pendings` outstanding TMA stores using `store_wait`. Note that the commit
    # groups for async copy and async TMA stores are separate.
    # Pass the shared source in `deps` to keep its storage live through the wait.
    tma.store_wait(pendings=0, deps=[smem])
```

### `memcpy_1d_tma_kernel` 逐段注释精译

| 代码位置 | 原文注释中文精译与语义解析 |
| :--- | :--- |
| `pid = gl.program_id(0)` | 我们无需显式传递张量的步长（Strides），因为这些步长信息已经存储在张量描述符中。 |
| `smem_layout: gl.constexpr = in_desc.layout`<br>`smem = gl.allocate_shared_memory(...)` | 每个张量描述符都包含一个共享内存布局（Shared Memory Layout）。全局内存与共享内存之间的数据搬运将严格按照该布局执行。 |
| `bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())` | 异步 TMA 读取的完成状态通过 `mbarrier` 对象追踪，它是一个驻留在共享内存中的 64 位对象。`mbarrier` 初始化时设有一个到达计数（Count）；每次被“到达（Arrive）”时计数减 1；当计数归零时，当前阶段（Phase）被标记为完成并推进到下一阶段。`mbarrier` **仅追踪当前阶段与上一阶段的状态**——这一点至关重要，因为如果 `mbarrier` 的阶段超前太多，等待方（Waiter）将会与之失步。 |
| `mbarrier.init(bar, count=1)` | 一次异步 TMA 完成时会向 `mbarrier` 触发一次到达（Arrive）。因此将 `mbarrier` 的初始计数设为 `1`，使其在 TMA 拷贝完成时即可完成当前阶段。 |
| `gl.static_assert(in_desc.block_type == out_desc.block_type)`<br>`gl.static_assert(in_desc.layout == out_desc.layout)` | 张量描述符关联有固定的分块形状（Block Shape），每次 TMA 请求拷贝描述符对应的一个分块。TMA 请求的坐标以分块起始位置的偏移量指定。越界读写的掩码保护由 TMA 硬件依据描述符中指定的张量形状自动处理。 |
| `mbarrier.expect(bar, in_desc.block_type.nbytes)`<br>`tma.async_load(in_desc, [pid * XBLOCK], bar, smem)` | 基于拷贝字节数追踪 TMA 读取的完成情况：`mbarrier.expect` 设置 `mbarrier` 所追踪的未完成字节数；将该屏障传入 TMA 异步加载后，随着硬件内存事务逐批完成，TMA 会原子地递减未完成字节数；当未完成字节数归零时，`mbarrier` 自动完成一次到达。 |
| `mbarrier.wait(bar, phase=0)` | 等待读取完成。我们通过阶段的**奇偶性（Parity）**——即 `0` 或 `1`——来查询 `mbarrier` 的完成状态。`mbarrier` 在初始化时默认处于“奇偶性 `1` 已完成”的状态，因此首次等待时我们等待 `phase=0`。 |
| `mbarrier.invalidate(bar)` | 使用完毕后，必须调用 `mbarrier.invalidate` 使该 `mbarrier` 失效。 |
| `tma.async_store(out_desc, [pid * XBLOCK], smem)` | 由于 TMA 存储（Store）直接从共享内存读取数据，我们甚至不需要把数据加载到寄存器中，可以直接将共享内存中的结果写回全局内存。 |
| `tma.store_wait(pendings=0, deps=[smem])` | 与 TMA 读取不同，TMA 存储的完成状态是通过**提交组（Commit Groups）**追踪的，这一点与 `cp.async` 异步拷贝类似。每次异步 TMA 存储都会被隐式提交到一个异步存储组中，我们可以通过 `store_wait` 等待，直到未完成的 TMA 存储数量不超过 `pendings` 个。注意：普通异步拷贝（`cp.async`）与异步 TMA 存储的提交组彼此**相互独立**。将共享内存源缓冲区传入 `deps=[smem]` 是为了确保在等待结束之前其底层共享内存存储区间保持活跃（不被编译器提前复用释放）。 |

---

## TMA 写入等待语义（TMA Store Waits）

TMA 存储操作存在两个关键的完成时间点：
1. **共享内存读取完成点**：TMA 引擎从共享内存中读完源分块数据；
2. **全局内存落盘完成点**：随后 TMA 引擎将该分块完整写入全局内存（HBM）。

默认情况下，`tma.store_wait(...)` **仅等待第一个完成点**。这意味着等待返回后，共享内存缓冲区可以被安全复用，但如果此时其他 CTA 尝试读取对应的全局内存位置，仍会产生**数据竞争（Data Race）**。

如果你确实需要等待数据分块彻底刷新至全局内存可见，则必须使用 `read_only=False` 变体。

下面的跨 CTA 消息传递示例展示了 `read_only=False` 与 `fence_async_shared()`、设备级释放-获取原子同步（Release-Acquire）协同工作的完整流程，同时附带了前文 1D TMA 拷贝的宿主机封装与单元测试：

```python
@gluon.jit
def tma_message_passing_kernel(message_desc, ready, output, MESSAGE_SIZE: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    offsets = gl.arange(0, MESSAGE_SIZE, layout)
    smem = gl.allocate_shared_memory(message_desc.dtype, message_desc.block_shape, message_desc.layout)

    if pid == 0:
        # CTA 0 sends a message by staging it in shared memory and then using
        # TMA to write it to HBM.
        smem.store(offsets + 1000)
        fence_async_shared()
        tma.async_store(message_desc, [0], smem)

        # Before signaling CTA 1, wait for the TMA write to become visible in HBM.
        tma.store_wait(pendings=0, read_only=False, deps=[smem])
        gl.atomic_xchg(ready, 1, sem="release", scope="gpu")
    else:
        # CTA 1 waits until the TMA message has been published, then reads it
        # back through TMA.
        ready_value = 0
        while ready_value != 1:
            ready_value = gl.atomic_add(ready, 0, sem="acquire", scope="gpu")

        bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar, count=1)
        mbarrier.expect(bar, message_desc.block_type.nbytes)
        tma.async_load(message_desc, [0], bar, smem)
        mbarrier.wait(bar, phase=0, deps=[smem])
        mbarrier.invalidate(bar)
        gl.store(output + offsets, smem.load(layout))


def tma_message_passing(MESSAGE_SIZE):
    message = torch.full((MESSAGE_SIZE, ), -1, dtype=torch.int32, device="cuda")
    ready = torch.zeros(1, dtype=torch.int32, device="cuda")
    output = torch.full((MESSAGE_SIZE, ), -1, dtype=torch.int32, device="cuda")

    block_shape = [MESSAGE_SIZE]
    layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.int32)
    message_desc = TensorDescriptor.from_tensor(message, block_shape, layout)
    tma_message_passing_kernel[(2, )](message_desc, ready, output, MESSAGE_SIZE, num_warps=1)
    return output


@pytest.mark.parametrize("MESSAGE_SIZE", [16])
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_tma_message_passing(MESSAGE_SIZE):
    output = tma_message_passing(MESSAGE_SIZE)
    expected = torch.arange(MESSAGE_SIZE, dtype=torch.int32, device="cuda") + 1000
    torch.testing.assert_close(expected, output, atol=0, rtol=0)


def memcpy_1d_tma(input, output, XBLOCK=8192):
    assert input.shape == output.shape

    # The layout for a tensor descriptor is always an NVMMASharedLayout. We can
    # use this helper to grab the default NVMMASharedLayout, but sometimes you
    # might need a different layout.
    block_shape = [XBLOCK]
    layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.float32)

    # Wrap the tensors in tensor descriptors.
    in_desc = TensorDescriptor.from_tensor(input, block_shape, layout)
    out_desc = TensorDescriptor.from_tensor(output, block_shape, layout)

    grid = (triton.cdiv(input.numel(), XBLOCK), )
    # Our kernel only uses scalars, so just a single warp is enough.
    memcpy_1d_tma_kernel[grid](in_desc, out_desc, XBLOCK, num_warps=1)


@pytest.mark.parametrize("XBLOCK", [64])
@pytest.mark.parametrize("xnumel", [40, 500])
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_memcpy_1d_tma(XBLOCK, xnumel):
    input = torch.randn(xnumel, device="cuda")
    output = torch.empty_like(input)
    memcpy_1d_tma(input, output, XBLOCK)
    torch.testing.assert_close(input, output, atol=0, rtol=0)
```

### 消息传递与 1D 拷贝封装函数注释精译

1. **发送端（`pid == 0`）**：CTA 0 先将消息 `offsets + 1000` 暂存到共享内存 `smem`，调用 `fence_async_shared()` 确保通用代理的共享内存写入对异步代理可见，再通过 `tma.async_store` 写入 HBM。在向 CTA 1 发送就绪信号前，必须调用 `tma.store_wait(pendings=0, read_only=False, deps=[smem])` 等待 TMA 写入在 HBM 中全局可见，随后以 GPU 作用域的 `release` 语义执行 `gl.atomic_xchg(ready, 1, sem="release", scope="gpu")`。
2. **接收端（`pid == 1`）**：CTA 1 通过 GPU 作用域的 `acquire` 语义轮询 `ready` 标志直到消息已发布，然后分配并初始化 `mbarrier`，借助 `tma.async_load` 从 HBM 将消息读回共享内存，调用 `mbarrier.wait(bar, phase=0, deps=[smem])` 等待加载完成并失效屏障，最后将数据从共享内存读入寄存器并写回 `output`。
3. **描述符布局与单 Warp 启动（`memcpy_1d_tma`）**：张量描述符关联的共享内存布局**始终**是 `NVMMASharedLayout`。通常可以调用 `gl.NVMMASharedLayout.get_default_for(block_shape, dtype)` 获取默认布局（但在某些特定场景下可能需要手动定制不同布局）。通过 `TensorDescriptor.from_tensor` 将 PyTorch 张量包装为张量描述符。由于 `memcpy_1d_tma_kernel` 仅使用标量指令发起 TMA 事务，因此启动网格时只需设置 `num_warps=1` 即可。

---

## 异步代理与通用代理的同步规则（Proxy Ordering）

接下来，我们将使用 TMA 重写上一篇教程中的多级流水线逐元素加法内核。内核的整体结构几乎保持不变，但现在我们需要为每个输入缓冲区分配一个独立的 `mbarrier` 来追踪读取完成状态；同时由于输出写回也改用 TMA，我们还需要为输出分块额外分配共享内存。

TMA 通过一条独立的硬件通路——**异步代理（Async Proxy）**——访问共享内存；而从寄存器读写共享内存（如 `smem.load()` / `smem.store()`）则经过**通用代理（Generic Proxy）**。跨代理的内存操作之间**默认不保证顺序**，因此必须显式使用 `fence_async_shared()` 建立内存排序。以下是几种典型的数据冒险（Hazard）及是否需要屏障的规则对比：

### 场景一：通用代理读共享内存后紧跟 TMA 异步加载（需要 `fence_async_shared`）

```python
value = smem.load()
fence_async_shared()
tma.async_load(desc, [0, 0], bar, smem)
```

如果没有 `fence_async_shared()`，在共享内存读取（通用代理）尚未完成时，`async_load`（异步代理）就可能已经开始覆写 `smem`（读后写 WAR 冒险）。

### 场景二：通用代理写共享内存后紧跟 TMA 异步存储（需要 `fence_async_shared`）

```python
smem.store(value)
fence_async_shared()
tma.async_store(desc, [0, 0], smem)
```

如果没有 `fence_async_shared()`，在共享内存写入（通用代理）尚未完成时，`async_store`（异步代理）就可能已经开始从 `smem` 读取旧数据（写后读 RAW 冒险）。

### 场景三：等待 TMA 异步加载的 `mbarrier` 后执行通用代理读取（无需 `fence_async_shared`）

需要注意的是，某些特定操作本身即隐含了某次内存事务的彻底完成，因此**不需要**额外插入 `fence_async_shared()`。例如等待 TMA 加载结果：

```python
tma.async_load(desc, [0, 0], bar, smem)
mbarrier.wait(bar, phase=0)
value = smem.load()
```

此处不需要 `fence_async_shared()`，因为在针对 TMA 读取屏障的 `mbarrier.wait` 返回之后，硬件已经保证异步代理对共享内存的写入彻底完成，随后的通用代理读取自然排序在其之后。

### 场景四：通过普通 `mbarrier.arrive` 同步后的跨代理写入（仍然需要 `fence_async_shared`）

上述“免屏障”特性**仅专用于 TMA 读取屏障**；在下面这种通过普通 `mbarrier.arrive` 触发到达的情况下，跨代理屏障仍然是必需的：

```python
smem.store(value)
mbarrier.arrive(bar, count=1)
mbarrier.wait(bar, phase=0)
fence_async_shared()
tma.async_store(desc, [0, 0], smem)
```

---

## 基于 TMA 的流水线逐元素加法内核

下面给出完整的多级缓冲 TMA 流水线逐元素加法实现，包括辅助设备函数 `issue_loads`、`perform_add`、主内核 `elementwise_add_tma_kernel`、宿主机启动函数 `elementwise_add_tma` 及参数化测试：

```python
@gluon.jit
def issue_loads(copy_index, a_desc, b_desc, a_smem, b_smem, bars, xoff, YBLOCK: gl.constexpr,
                num_buffers: gl.constexpr):
    # Track completion of both TMA reads with the same mbarrier.
    yoff = copy_index * YBLOCK
    bar = bars.index(copy_index % num_buffers)
    mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
    tma.async_load(a_desc, [xoff, yoff], bar, a_smem.index(copy_index % num_buffers))
    tma.async_load(b_desc, [xoff, yoff], bar, b_smem.index(copy_index % num_buffers))
    return copy_index + 1


@gluon.jit
def perform_add(read_index, bars, a_smem, b_smem, c_smem, c_desc, xoff, layout: gl.constexpr, YBLOCK: gl.constexpr,
                num_buffers: gl.constexpr):
    # Wait for the copy from num_buffers-1 iterations ago to complete.
    read_phase = read_index // num_buffers & 1
    mbarrier.wait(bars.index(read_index % num_buffers), read_phase)
    a_val = a_smem.index(read_index % num_buffers).load(layout)
    b_val = b_smem.index(read_index % num_buffers).load(layout)
    c_val = a_val + b_val
    yoff = read_index * YBLOCK
    # Pipeline the store by rotating the store wait.
    tma.store_wait(pendings=0, deps=[c_smem])
    c_smem.store(c_val)
    fence_async_shared()
    # Issue the store without waiting for it.
    tma.async_store(c_desc, [xoff, yoff], c_smem)
    return read_index + 1


@gluon.jit
def elementwise_add_tma_kernel(  #
        a_desc, b_desc, c_desc, xnumel, ynumel,  #
        XBLOCK: gl.constexpr, YBLOCK: gl.constexpr, num_buffers: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    xoff = pid * XBLOCK

    dtype: gl.constexpr = a_desc.type.block_type.element_ty
    # Allocate multibuffered shared memory for the input buffers.
    a_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], a_desc.layout)
    b_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], b_desc.layout)

    # Allocate shared memory for the TMA store.
    c_smem = gl.allocate_shared_memory(dtype, [XBLOCK, YBLOCK], c_desc.layout)

    # Allocate mbarriers to track completion of the TMA reads.
    bars = gl.allocate_shared_memory(gl.int64, [num_buffers, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(num_buffers):
        mbarrier.init(bars.index(i), count=1)

    copy_index = 0
    read_index = 0

    for _ in gl.static_range(num_buffers - 1):
        copy_index = issue_loads(copy_index, a_desc, b_desc, a_smem, b_smem, bars, xoff, YBLOCK, num_buffers)

    for _ in range(gl.cdiv(ynumel, YBLOCK) - (num_buffers - 1)):
        copy_index = issue_loads(copy_index, a_desc, b_desc, a_smem, b_smem, bars, xoff, YBLOCK, num_buffers)
        read_index = perform_add(read_index, bars, a_smem, b_smem, c_smem, c_desc, xoff, layout, YBLOCK, num_buffers)

    for _ in gl.static_range(num_buffers - 1):
        read_index = perform_add(read_index, bars, a_smem, b_smem, c_smem, c_desc, xoff, layout, YBLOCK, num_buffers)

    for i in gl.static_range(num_buffers):
        mbarrier.invalidate(bars.index(i))

    # Wait for the last store to complete.
    tma.store_wait(pendings=0, deps=[c_smem])


def elementwise_add_tma(a, b, c, XBLOCK=32, YBLOCK=64, num_buffers=2):
    assert a.shape == b.shape == c.shape
    xnumel, ynumel = a.shape
    grid = (triton.cdiv(xnumel, XBLOCK), )

    block_shape = [XBLOCK, YBLOCK]
    # TMA descriptors require NVMMASharedLayout.
    layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.float32)

    # The strides of TMA descriptors must be 16-byte aligned.
    a_desc = TensorDescriptor.from_tensor(a, block_shape, layout)
    b_desc = TensorDescriptor.from_tensor(b, block_shape, layout)
    c_desc = TensorDescriptor.from_tensor(c, block_shape, layout)
    elementwise_add_tma_kernel[grid](a_desc, b_desc, c_desc, xnumel, ynumel, XBLOCK, YBLOCK, num_buffers)


@pytest.mark.parametrize("xnumel, ynumel", [(1000, 2000), (4000, 120)])
@pytest.mark.parametrize("XBLOCK, YBLOCK", [(32, 64)])
@pytest.mark.parametrize("num_buffers", [1, 2, 3])
@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_elementwise_add_pipelined(xnumel, ynumel, XBLOCK, YBLOCK, num_buffers):
    a = torch.randn(xnumel, ynumel, device="cuda")
    b = torch.randn(xnumel, ynumel, device="cuda")
    c = torch.empty_like(a, device="cuda")
    elementwise_add_tma(a, b, c, XBLOCK, YBLOCK, num_buffers)
    torch.testing.assert_close(a + b, c, atol=0, rtol=0)
```

### 流水线内核关键注释精译

- **单屏障合并追踪双输入（`issue_loads`）**：使用同一个 `mbarrier`（`bars.index(copy_index % num_buffers)`）同时追踪 `a_desc` 与 `b_desc` 两次 TMA 异步加载，只需将期望字节数设为二者分块字节数之和 `a_desc.block_type.nbytes + b_desc.block_type.nbytes`。
- **相位奇偶翻转与存储流水化（`perform_add`）**：
  - 通过 `read_phase = read_index // num_buffers & 1` 计算当前缓冲槽对应的预期阶段奇偶性，等待 `num_buffers - 1` 轮之前发起的异步加载完成。
  - 通过“**旋转存储等待（Rotating the Store Wait）**”实现 TMA 存储流水化：在向 `c_smem` 写入本轮计算结果之前先调用 `tma.store_wait(pendings=0, deps=[c_smem])` 等待**上一轮**存储读完 `c_smem`；随后写入 `c_smem`、插入 `fence_async_shared()`、发起本轮 `tma.async_store` 而不立即等待其完成，使其与下一轮循环的计算及加载重叠。
- **主内核生命周期管理（`elementwise_add_tma_kernel`）**：为输入 `a_smem`/`b_smem` 分配 `num_buffers` 级多缓冲共享内存，为输出 `c_smem` 分配单缓冲共享内存，为 `bars` 分配 `num_buffers` 个 `mbarrier` 并逐一初始化；按序执行序言（Prologue，预填 `num_buffers - 1` 轮加载）、稳态主循环（Steady-State Loop）与尾声（Epilogue，排空剩余 `num_buffers - 1` 轮计算与存储）；最后逐一失效全部 `mbarrier`，并在退出前调用 `tma.store_wait(pendings=0, deps=[c_smem])` 等待最后一次 TMA 存储完成。
- **描述符要求（`elementwise_add_tma`）**：TMA 张量描述符强制要求使用 `NVMMASharedLayout`，并且张量的步长（Strides）必须满足 **16 字节对齐**。

---

## 性能基准测试与共享内存容量分析

下面将基于 TMA 的流水线内核与上一篇教程中基于 `cp.async` 的流水线内核（`t3.elementwise_add_pipelined`）在 $32768 \times 32768$ 的 `float32` 张量上进行吞吐率对比测试：

```python
if __name__ == "__main__":
    print("Benchmarking elementwise_add")
    print("============================")
    xnumel, ynumel = 32 * 1024, 32 * 1024
    A = torch.randn(xnumel, ynumel, device="cuda")
    B = torch.randn(xnumel, ynumel, device="cuda")
    C = torch.empty_like(A, device="cuda")

    XBLOCK = 32
    YBLOCK = 64
    num_buffers = 2

    ms = triton.testing.do_bench(lambda: t3.elementwise_add_pipelined(A, B, C, XBLOCK, YBLOCK, num_buffers))
    print(f"elementwise_add_pipelined: {t3.get_throughput(ms, C):.2f} TB/s")

    ms = triton.testing.do_bench(lambda: elementwise_add_tma(A, B, C, XBLOCK, YBLOCK, num_buffers))
    print(f"elementwise_add_tma: {t3.get_throughput(ms, C):.2f} TB/s")
```

官方基准实测输出：

```text
elementwise_add_pipelined: 4.20 TB/s
elementwise_add_tma: 5.50 TB/s
```

仅仅切换到 TMA 就已经带来了显著的性能飞跃（从 `4.20 TB/s` 提升至 `5.50 TB/s`）。

由于内核现在拥有更充裕的寄存器余量（Register Room），我们可以进一步增大单次处理的分块尺寸。在实际编译执行中，峰值寄存器占用仍会保持在较低水平，因为编译器会自动在内层循环中交错调度共享内存加载、加法运算与共享内存写回指令。此时，限制分块尺寸继续增大的主要因素变成了**共享内存容量**。

每个 SM 拥有 **228 KB** 共享内存：
- 如果采用 `128x128xf32` 分块（单块 $64\text{ KB}$），共享内存容量不足以支撑两个输入张量的双缓冲（仅输入双缓冲即需 $2 \times 2 \times 64\text{ KB} = 256\text{ KB} > 228\text{ KB}$）；
- 如果采用 `64x128xf32` 分块（单块 $32\text{ KB}$）配合三缓冲（`num_buffers = 3`），总共享内存占用为 $(3 + 3 + 1) \times 32\text{ KB} = 224\text{ KB}$，恰好能够装入 228 KB 的 SM 共享内存上限内。

下面测试增大分块尺寸与流水线深度后的性能表现：

```python
if __name__ == "__main__":
    XBLOCK = 64
    YBLOCK = 128
    num_buffers = 3
    ms = triton.testing.do_bench(lambda: elementwise_add_tma(A, B, C, XBLOCK, YBLOCK, num_buffers))
    print(f"elementwise_add_tma (64x128x3): {t3.get_throughput(ms, C):.2f} TB/s")
```

官方基准实测输出：

```text
elementwise_add_tma (64x128x3): 5.90 TB/s
```

通过增大分块尺寸并加深流水线级数，我们获得了进一步的吞吐率提升（`5.50 TB/s` $\to$ `5.90 TB/s`）。

---

## TMA 对齐限制与核心要点总结

### TMA 操作的硬件对齐限制

在使用 TMA 时必须严格遵守以下两项坐标对齐约束：
- **最内维坐标必须满足 16 字节对齐**：例如对于 `float16`（单元素 2 字节）张量，以坐标 `[8, 4]` 发起 `async_load` 是**非法的**（最内维偏移 $4 \times 2 = 8\text{ B} \not\equiv 0 \pmod{16}$），而坐标 `[4, 8]` 则是**合法的**（最内维偏移 $8 \times 2 = 16\text{ B} \equiv 0 \pmod{16}$）。
- **`fp4_padded` 布局的特殊对齐要求**：如果共享内存布局为 `fp4_padded`，最内维坐标必须满足 **128 字节对齐**。

### 核心要点（Main Takeaways）

1. **独立的异步硬件数据通路**：TMA 通过独立且通常更快的硬件通路（Async Proxy）在共享内存与全局内存之间搬运数据。
2. **读写分离的异步完成追踪机制**：TMA 指令完全异步执行；我们使用 **`mbarrier`** 追踪异步读取的完成状态，使用**提交组（Commit Groups / `tma.store_wait`）**追踪异步存储的完成状态。
3. **寄存器压力与寻址灵活性的权衡**：TMA 显著降低了寄存器压力，但限制了寻址灵活性；取决于全局张量的内存布局与对齐条件，并非所有场景都能够直接使用 TMA。
4. **跨代理显式同步要求**：TMA 指令可以高效地组织为多级软件流水线，但在异步代理（Async Proxy）与通用代理（Generic Proxy）交互时，必须通过显式内存屏障（如 `fence_async_shared()`）保证访存顺序。
