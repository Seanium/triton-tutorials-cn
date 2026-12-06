本教程系统介绍 NVIDIA TMA（Tensor Memory Accelerator）硬件引擎的 **im2col 模式（TMA im2col mode）**，并将其应用于构建端到端的 **隐式 GEMM 二维卷积（Implicit GEMM Conv2D）** 高性能内核。通过复用 `07-persistence.py` 中的统一 MMA 抽象，同一套内核代码无需修改即可同时运行于 Hopper（WGMMA）与 Blackwell（`tcgen05` MMA）架构之上。

> 本页严格忠实于官方上游源码 `upstream/tutorials/gluon/13-conv-im2col.py`，完整保留全部可运行 Python/Gluon 代码、5 个渐进式 TMA im2col 示例、完整卷积内核与测试验证逻辑，并对所有文档字符串、参数说明、ASCII 示意图与终端输出进行逐段中文精译与结构化整理。

---

## 教程概览与 TMA im2col 模式参数规范

本教程依次涵盖以下六大核心主题：

1. **4D NHWC 张量上的 TMA im2col 基础原理**；
2. **`TensorDescriptorIm2Col` 各参数如何精确控制空间访问边界**；
3. **五种典型加载模式实践**（基础无填充、填充区域读取、偏移量平移访问窗口、跨 Batch 连续加载、多 Batch 叠加填充边界）；
4. **二维卷积（2D Convolution）的滑动窗口计算机制**；
5. **将卷积等价转化为矩阵乘法（GEMM）的 im2col 算法**；
6. **基于 TMA im2col + 统一 MMA 抽象的端到端卷积内核**（同时兼容 Hopper 与 Blackwell）。

通过复用 `07-persistence.py` 中的 MMA 抽象层，同一套内核实现能够在 Hopper（WGMMA）和 Blackwell（`tcgen05` MMA）上直接运行，避免重复代码。

**先修教程与官方参考：**
- `04-tma.py`：TMA 基础（张量描述符与异步拷贝）
- `05-wgmma.py`：Hopper 线程束组矩阵乘累加（WGMMA）基础
- `06-tcgen05.py`：Blackwell 架构上的 `tcgen05` 矩阵乘法
- `07-persistence.py`：统一 MMA 抽象（`WGMMA` / `MMAv5`）与持久化内核
- PTX 官方规范参考：`https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-im2col-mode`

### TMA im2col 模式参数与边界规则

以下描述符字段与访问边界规则专属于处于 im2col 模式下的 `TensorDescriptorIm2Col`：

| 参数类别 | 字段 / 接口 | 定义与硬件语义 |
| :--- | :--- | :--- |
| **分块形状（Block Shape）** | `block_shape = [pixelsPerColumn, channelsPerPixel]` | `pixelsPerColumn`：从空间与批量维度 `[N, H, W]` 中一次收集的像素总数；`channelsPerPixel`：每个像素从通道维 `[C]` 读取的通道数 |
| **张量描述符参数** | 输入张量 `[N, H, W, C]` | 采用 **NHWC** 内存布局（通道维 $C$ 连续） |
| | `pixel_box_lower_corner = [H_lo, W_lo]` | 像素边界盒下角点，相对于 `(0, 0)` 的偏移量 |
| | `pixel_box_upper_corner = [H_hi, W_hi]` | 像素边界盒上角点，相对于 `[H - 1, W - 1]` 的偏移量 |
| | `element_strides = [1, 1, 1, 1]` | 各维度的步进跨度（`[1, 1, 1, 1]` 表示逐元素连续访问；步长卷积中可设为 `[1, stride, stride, 1]`） |
| | `padding = "zero"` 或 `"nan"` | 越界访问时的硬件自动填充值 |
| **访问边界（Access Boundary）** | 闭区间 $[\text{Lower}, \text{Upper}]$ | $\text{Lower} = \text{pixel\_box\_lower\_corner} + \text{offsets}$；$\text{Upper} = [H - 1, W - 1] + \text{pixel\_box\_upper\_corner} + \text{offsets}$。全局显存中的原始输入张量**无需预先填充**；只要访问坐标超出 $[0, 0]$ 至 $[H - 1, W - 1]$ 的合法范围，TMA 硬件即自动填入 `padding` 指定值 |
| **异步加载原语** | `async_load_im2col(tensor_desc, coord, offsets, barrier, result)` | `coord = [batch_idx, start_h, start_w, channel_start]` 为起始坐标；`offsets = [h_offset, w_offset]` 为 16 位有符号整数（`i16`）空间偏移量。实际加载的首个像素位置为 `(batch_idx, start_h + h_offset, start_w + w_offset, channel_start)` |

### 依赖导入与硬件架构检查

```python
import importlib
import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

from triton.experimental.gluon.nvidia.hopper import TensorDescriptor, TensorDescriptorIm2Col
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma

t7 = importlib.import_module("07-persistence")

if __name__ == "__main__" and not t7.is_hopper_or_newer():
    raise RuntimeError("This tutorial requires Hopper or newer NVIDIA GPU")
```

---

## 教程动机：二维卷积、im2col 算法与 TMA im2col 的优势

在深入具体内核之前，我们先阐明 **im2col 卷积** 的核心思想——将每个滑动窗口局部块（Patch）展平为矩阵的一行，从而把卷积重写为标准 GEMM；随后说明为何 **TMA im2col 模式** 极其契合该计算模式：它在硬件中直接完成卷积风格的地址生成与越界填充，使内核索引大幅简化，并将更多片上寄存器与算力资源留给 MMA 矩阵计算。

### 什么是二维卷积（2D Convolution）？

二维卷积将一个小型卷积核（Filter / Kernel）在输入特征图上滑动，并在每个输出位置计算加权求和。以单通道 $3 \times 3$ 输入、$2 \times 2$ 卷积核（步长 `stride=1`、无填充 `padding=0`）为例，输出大小为 $2 \times 2$：

```text
Input (3x3):        Filter (2x2):       Output (2x2):
+---+---+---+       +----+----+          +----+----+
| a | b | c |       | w0 | w1 |          | y0 | y1 |
+---+---+---+       +----+----+          +----+----+
| d | e | f |       | w2 | w3 |          | y2 | y3 |
+---+---+---+       +----+----+          +----+----+
| g | h | i |
+---+---+---+
```

每个输出元素都是卷积核与对应输入子区域的内积：

```text
y0 = a*w0 + b*w1 + d*w2 + e*w3
y1 = b*w0 + c*w1 + e*w2 + f*w3
y2 = d*w0 + e*w1 + g*w2 + h*w3
y3 = e*w0 + f*w1 + h*w2 + i*w3
```

推广到**多输入通道（$C_i$）**与**多输出通道（$C_o$）**的通用形式：

$$
y[n, o_h, o_w, c_o] = \sum_{r=0}^{R-1} \sum_{s=0}^{S-1} \sum_{c_i=0}^{C_i-1} \text{input}\big[n,\; o_h \cdot \text{stride} + r - \text{pad},\; o_w \cdot \text{stride} + s - \text{pad},\; c_i\big] \cdot \text{weight}[c_o, r, s, c_i]
$$

这种对 $(r, s, c_i)$ 三重维度的嵌套归约求和，正是将卷积转化为矩阵乘法（GEMM）的数学关键。

### im2col 算法

**im2col**（Image to Column）通过重排输入数据，把卷积变换为标准的矩阵乘法（GEMM），核心步骤如下：

1. 对每一个输出空间位置 $(n, o_h, o_w)$，提取与卷积核重叠的 $R \times S \times C_i$ 输入局部块（Patch）；
2. 将该局部块展平为长度为 $K = R \cdot S \cdot C_i$ 的单行向量；
3. 将所有输出位置对应的行堆叠成矩阵 $\mathbf{A}$，形状为 $[M, K]$；
4. 将卷积核重塑为权重矩阵 $\mathbf{W}$，形状为 $[C_o, K]$；
5. 卷积输出即为标准矩阵乘法 $\mathbf{A} \mathbf{W}^\top$！

其中 $M = N \cdot \text{out\_h} \cdot \text{out\_w}$，$K = R \cdot S \cdot C_i$。沿用上面的 $3 \times 3$ 输入与 $2 \times 2$ 卷积核（`stride=1`, `pad=0`, $C_i=1, C_o=1$）示例：

```text
Example: 3x3 input, 2x2 filter, stride=1, no padding => 2x2 output

Step 1: Extract patches for each output position
-------------------------------------------------
y0 at (0,0): patch = [a, b, d, e]
y1 at (0,1): patch = [b, c, e, f]
y2 at (1,0): patch = [d, e, g, h]
y3 at (1,1): patch = [e, f, h, i]

Step 2: Stack patches into im2col matrix A (M=4, K=4)
-----------------------------------------------------
         K = R*S*Ci = 4
         <------------->
     A = | a  b  d  e |  <- y0     ^
         | b  c  e  f |  <- y1     | M = 4
         | d  e  g  h |  <- y2     |
         | e  f  h  i |  <- y3     v

Note: overlapping patches share input elements (e.g., 'e' appears in all 4 rows).

Step 3: Reshape filter into weight matrix W (Co=1, K=4)
-------------------------------------------------------
     W = | w0 w1 w2 w3 |

Step 4: Output = A @ W^T
------------------------
                   | w0 |     | y0 |
     A  @  W^T  =  | w1 |  =  | y1 |
     (4x4)(4x1)    | w2 |     | y2 |
                   | w3 |     | y3 |
                              (4x1)

With Co output channels, W is (Co x K) and Output is (M x Co).
```

### 为什么 TMA im2col 模式对卷积如此有价值？

- 在上述矩阵视角中，矩阵 $\mathbf{A}$ 的每一行都对应一个输出位置的输入局部块。
- 内层循环中，每个卷积核采样点与通道块都需要反复求值地址索引表达式 `oh*stride + r - pad` 与 `ow*stride + s - pad`。
- 纯软件地址生成与边界判定会在最需要榨干 MMA 吞吐量的内层循环里显著增加整数 ALU 运算量与寄存器压力。
- `TensorDescriptorIm2Col` 只需在宿主机端**一次性**编码步长（stride）、填充（padding）和像素边界盒（pixel box），随后由 **TMA 硬件引擎**直接完成聚集地址计算与越界零填充。
- 设备端内核只需发出简洁的 `coord` + `offsets` 异步加载指令，即可将全部精力集中在 MMA 流水调度上，代码既清晰又通常具备更高的执行性能。

以下示例展示了多次 TMA im2col 加载如何逐块构建矩阵 $\mathbf{A}$（沿用 $3 \times 3$ 输入、$2 \times 2$ 卷积核、`stride=1`、`pad=0`）：

```text
Use the same setup as above: 3x3 input, 2x2 filter, stride=1, pad=0.

Input (same symbols as the matrix example):
      W=0 W=1 W=2
H=0    a   b   c
H=1    d   e   f
H=2    g   h   i

For each output position (oh, ow), TMA im2col uses:
  coord = [n, oh*stride - pad, ow*stride - pad, ci_blk]

Then one load is issued per filter offset (r, s):
  offsets=[0,0], [0,1], [1,0], [1,1]

(oh=0, ow=0), coord=[n,0,0,ci_blk] -> first column of A:
  [ a,
    b,
    d,
    e ]
The width/channel dimension is Ci.
(oh=0, ow=1), coord=[n,0,1,ci_blk] -> [b, c, e, f] = second column of A
(oh=1, ow=0), coord=[n,1,0,ci_blk] -> [d, e, g, h] = third column of A
(oh=1, ow=1), coord=[n,1,1,ci_blk] -> [e, f, h, i] = fourth column of A
This is exactly the "image to column" idea: each output-position patch
from the image is flattened and stored as one column of A.

Stacking these multiple loads across output positions forms A:
  | a  b  d  e |
  | b  c  e  f |
  | d  e  g  h |
  | e  f  h  i |

In the real kernel, this is executed in the K-loop as one
async_load_im2col per (r, s, ci_block).
```

---

## 全部示例共享的基础内核与辅助启动函数

接下来的 5 个递进示例全部共用同一个极简 Gluon 设备端内核 `tma_im2col_kernel`——它们之间唯一的区别仅在于 `TensorDescriptorIm2Col` 描述符配置以及传入的加载坐标 `coord` 与偏移量 `offsets`：

```python
@gluon.jit
def tma_im2col_kernel(in_desc, out_desc, coord_n: int, coord_h: int, coord_w: int, coord_c: int, offset_h: tl.constexpr,
                      offset_w: tl.constexpr):
    """Generic im2col kernel with configurable coordinates and offsets."""
    smem = ttgl.allocate_shared_memory(in_desc.dtype, in_desc.block_shape, in_desc.layout)

    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, in_desc.block_type.nbytes)

    # TMA im2col load with specified coordinates and offsets
    tma.async_load_im2col(
        in_desc,
        [coord_n, coord_h, coord_w, coord_c],
        [offset_h, offset_w],
        bar,
        smem,
    )

    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)

    tma.async_store(out_desc, [0, 0], smem)
    tma.store_wait(pendings=0, deps=[smem])


def run_tma_im2col(title, pixel_box_lower_corner, pixel_box_upper_corner, coord, offsets):
    """
    Shared function for all im2col examples.

    Args:
        title: Description to print
        pixel_box_lower_corner: [H_lo, W_lo] lower boundary for TMA access
        pixel_box_upper_corner: [H_hi, W_hi] upper boundary offset for TMA access
        coord: [N, H, W, C] starting coordinates
        offsets: [h_offset, w_offset] spatial offsets
    """
    # Create input tensor with values 1-16 and output tensor
    inp = torch.arange(1, 17, device="cuda", dtype=torch.float32).unsqueeze(1).repeat(1, 32).reshape(1, 4, 4, 32)
    out = torch.zeros(16, 32, device="cuda", dtype=torch.float32)

    block_shape = [16, 32]
    layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)

    in_desc = TensorDescriptorIm2Col.from_tensor(
        inp,
        block_shape,
        layout,
        padding="zero",
        element_strides=[1, 1, 1, 1],
        pixel_box_lower_corner=pixel_box_lower_corner,
        pixel_box_upper_corner=pixel_box_upper_corner,
    )
    out_desc = TensorDescriptor.from_tensor(out, block_shape, layout)

    tma_im2col_kernel[(1, )](in_desc, out_desc, *coord, *offsets, num_warps=1)

    print(title)
    print("\nLoaded data (pixel_id, value):")
    for pixel_id in range(16):
        value = int(out[pixel_id, 0].item())
        print(f"  pixel {pixel_id:2d}: {value}")

    return inp, out
```

---

## 示例 1：基础加载（无填充）

从形状为 `[1, 4, 4, 32]` 的张量中完整加载全部 16 个像素（$4 \times 4$ 网格）：

- `coord = [0, 0, 0, 0]`，`offsets = [0, 0]`
- 访问边界：$H \in [0, 3]$，$W \in [0, 3]$（精确覆盖原始张量）

```python
def run_tma_im2col_simple():
    inp, out = run_tma_im2col(
        title="Example 1: Basic loading (no padding)",
        pixel_box_lower_corner=[0, 0],
        pixel_box_upper_corner=[0, 0],
        coord=[0, 0, 0, 0],
        offsets=[0, 0],
    )
    torch.testing.assert_close(out, inp.reshape(16, 32), atol=0, rtol=0)


@pytest.mark.skipif(not t7.is_hopper_or_newer(), reason="Requires Hopper")
def test_tma_im2col_simple():
    run_tma_im2col_simple()
```

### 示例 1 机制解析

- **配置**：`pixel_box_lower_corner = [0, 0]`、`pixel_box_upper_corner = [0, 0]`（无填充），`coord = [0, 0, 0, 0]`、`offsets = [0, 0]`。
- **访问边界**：$H \in [0, 3]$、$W \in [0, 3]$。
- **预期输出**：通道维在内存中连续排布，每个像素顺序存储 32 个通道；16 个像素按行优先依次读出数值 `1` 到 `16`：

```text
Loaded data: pixel 0->1, pixel 1->2, ..., pixel 15->16

Input [1, 4, 4, 32] spatial layout:     Output [16, 32] pixel order:
Channel dimension is contiguous: each pixel stores 32 channels in order.

+----+----+----+----+                   pixel  0 = (H=0,W=0) -> value 1
|  1 |  2 |  3 |  4 |  H=0              pixel  1 = (H=0,W=1) -> value 2
+----+----+----+----+                   ...
|  5 |  6 |  7 |  8 |  H=1              pixel 15 = (H=3,W=3) -> value 16
+----+----+----+----+
|  9 | 10 | 11 | 12 |  H=2
+----+----+----+----+
| 13 | 14 | 15 | 16 |  H=3
+----+----+----+----+
  W=0  W=1  W=2  W=3
```

```python
if __name__ == "__main__":
    run_tma_im2col_simple()
    print("\n" + "=" * 50 + "\n")
```

运行输出：

```text
Example 1: Basic loading (no padding)

Loaded data (pixel_id, value):
  pixel  0: 1
  pixel  1: 2
  pixel  2: 3
  pixel  3: 4
  pixel  4: 5
  pixel  5: 6
  pixel  6: 7
  pixel  7: 8
  pixel  8: 9
  pixel  9: 10
  pixel 10: 11
  pixel 11: 12
  pixel 12: 13
  pixel 13: 14
  pixel 14: 15
  pixel 15: 16

==================================================
```

---

## 示例 2：从填充区域加载（Padded Region）

当设置 `pixel_box_lower_corner = [-1, -1]` 且 `pixel_box_upper_corner = [-1, -1]` 时，访问边界变为 $H \in [-1, 2]$、$W \in [-1, 2]$。所有负坐标均位于原始张量外部，TMA 硬件会自动将其填充为 `0`。

```python
def run_tma_im2col_padded():
    _, out = run_tma_im2col(
        title="Example 2: Loading from padded region",
        pixel_box_lower_corner=[-1, -1],
        pixel_box_upper_corner=[-1, -1],
        coord=[0, -1, -1, 0],
        offsets=[0, 0],
    )
    # Expected: row H=-1 all padded, then each row has W=-1 padded
    expected = torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11], device="cuda", dtype=torch.float32)
    torch.testing.assert_close(out[:, 0], expected, atol=0, rtol=0)


@pytest.mark.skipif(not t7.is_hopper_or_newer(), reason="Requires Hopper")
def test_tma_im2col_padded():
    run_tma_im2col_padded()
```

### 示例 2 机制解析

- **配置**：`pixel_box_lower_corner = [-1, -1]`、`pixel_box_upper_corner = [-1, -1]`，`coord = [0, -1, -1, 0]`、`offsets = [0, 0]`。
- **访问边界计算**（当 `offsets = [0, 0]`）：
  - $\text{Lower} = \text{pixel\_box\_lower\_corner} + \text{offsets} = [-1, -1] + [0, 0] = [-1, -1]$
  - $\text{Upper} = [H - 1, W - 1] + \text{pixel\_box\_upper\_corner} + \text{offsets} = [3, 3] + [-1, -1] + [0, 0] = [2, 2]$
  - 最终窗口：$H \in [-1, 2]$、$W \in [-1, 2]$，负坐标区域超出原始张量边界，由 TMA 硬件在加载时即时补零（无需在全局显存中存储填充值）。

```text
pixel  0: 0  (H=-1, W=-1) padded     pixel  8: 0  (H=1, W=-1) padded
pixel  1: 0  (H=-1, W=0)  padded     pixel  9: 5  (H=1, W=0)  actual
pixel  2: 0  (H=-1, W=1)  padded     pixel 10: 6  (H=1, W=1)  actual
pixel  3: 0  (H=-1, W=2)  padded     pixel 11: 7  (H=1, W=2)  actual
pixel  4: 0  (H=0, W=-1)  padded     pixel 12: 0  (H=2, W=-1) padded
pixel  5: 1  (H=0, W=0)   actual     pixel 13: 9  (H=2, W=0)  actual
pixel  6: 2  (H=0, W=1)   actual     pixel 14: 10 (H=2, W=1)  actual
pixel  7: 3  (H=0, W=2)   actual     pixel 15: 11 (H=2, W=2)  actual
```

空间窗口可视化：

```text
Original 4x4 tensor:              Access boundary H in [-1,2], W in [-1,2]:
Note: padded cells are not stored in global memory; TMA fills them on load.

     W=0  W=1  W=2  W=3                 W=-1  W=0  W=1  W=2
    +----+----+----+----+              +----+----+----+----+
H=0 |  1 |  2 |  3 |  4 |          H=-1|  0 |  0 |  0 |  0 | <- padded
    +----+----+----+----+              +----+----+----+----+
H=1 |  5 |  6 |  7 |  8 |          H=0 |  0 |  1 |  2 |  3 |
    +----+----+----+----+              +----+----+----+----+
H=2 |  9 | 10 | 11 | 12 |          H=1 |  0 |  5 |  6 |  7 |
    +----+----+----+----+              +----+----+----+----+
H=3 | 13 | 14 | 15 | 16 |          H=2 |  0 |  9 | 10 | 11 |
    +----+----+----+----+              +----+----+----+----+
                                        ^
                                     padded (W<0)
```

```python
if __name__ == "__main__":
    run_tma_im2col_padded()
    print("\n" + "=" * 50 + "\n")
```

运行输出：

```text
Example 2: Loading from padded region

Loaded data (pixel_id, value):
  pixel  0: 0
  pixel  1: 0
  pixel  2: 0
  pixel  3: 0
  pixel  4: 0
  pixel  5: 1
  pixel  6: 2
  pixel  7: 3
  pixel  8: 0
  pixel  9: 5
  pixel 10: 6
  pixel 11: 7
  pixel 12: 0
  pixel 13: 9
  pixel 14: 10
  pixel 15: 11

==================================================
```

---

## 示例 3：通过 `offsets` 平移访问边界

复用与示例 2 **完全相同**的 `TensorDescriptorIm2Col` 与起始坐标 `coord = [0, -1, -1, 0]`，仅将 `offsets` 修改为 `[1, 1]`。这会把整个 $4 \times 4$ 访问边界从 $[-1, 2]$ 平移至 $[0, 3]$，恰好完全覆盖原始张量数据。

```python
def run_tma_im2col_offset():
    inp, out = run_tma_im2col(
        title="Example 3: Offset shifts access to original tensor",
        pixel_box_lower_corner=[-1, -1],
        pixel_box_upper_corner=[-1, -1],
        coord=[0, -1, -1, 0],
        offsets=[1, 1],
    )
    # Offset shifts access to exactly the original tensor [0,3] x [0,3]
    torch.testing.assert_close(out, inp.reshape(16, 32), atol=0, rtol=0)


@pytest.mark.skipif(not t7.is_hopper_or_newer(), reason="Requires Hopper")
def test_tma_im2col_offset():
    run_tma_im2col_offset()
```

### 示例 3 机制解析

- **配置**：`pixel_box_lower_corner = [-1, -1]`、`pixel_box_upper_corner = [-1, -1]`，`coord = [0, -1, -1, 0]`，`offsets = [1, 1]`。
- **访问边界计算**：
  - $\text{Lower} = [-1, -1] + [1, 1] = [0, 0]$
  - $\text{Upper} = [3, 3] + [-1, -1] + [1, 1] = [3, 3]$
  - 结果：$H \in [0, 3]$、$W \in [0, 3]$，精确覆盖原始张量。

示例 2 与示例 3 对比：

```text
Example 2 (offsets=[0,0]):           Example 3 (offsets=[1,1]):
Access H in [-1, 2], W in [-1, 2]    Access H in [0, 3], W in [0, 3]

     W=-1  W=0  W=1  W=2                  W=0  W=1  W=2  W=3
    +----+----+----+----+              +----+----+----+----+
H=-1|  0 |  0 |  0 |  0 |          H=0 |  1 |  2 |  3 |  4 |
    +----+----+----+----+              +----+----+----+----+
H=0 |  0 |  1 |  2 |  3 |          H=1 |  5 |  6 |  7 |  8 |
    +----+----+----+----+              +----+----+----+----+
H=1 |  0 |  5 |  6 |  7 |          H=2 |  9 | 10 | 11 | 12 |
    +----+----+----+----+              +----+----+----+----+
H=2 |  0 |  9 | 10 | 11 |          H=3 | 13 | 14 | 15 | 16 |
    +----+----+----+----+              +----+----+----+----+

Key insight: offsets=[1,1] shifts the 4x4 access window from
the padded region to exactly cover the original tensor data.
```

```python
if __name__ == "__main__":
    run_tma_im2col_offset()
    print("\n" + "=" * 50 + "\n")
```

运行输出：

```text
Example 3: Offset shifts access to original tensor

Loaded data (pixel_id, value):
  pixel  0: 1
  pixel  1: 2
  pixel  2: 3
  pixel  3: 4
  pixel  4: 5
  pixel  5: 6
  pixel  6: 7
  pixel  7: 8
  pixel  8: 9
  pixel  9: 10
  pixel 10: 11
  pixel 11: 12
  pixel 12: 13
  pixel 13: 14
  pixel 14: 15
  pixel 15: 16

==================================================
```

---

## 示例 4：跨多批次（Multi-Batch）连续加载

本示例展示如何单次加载跨越多个样本图像（Batch）的像素序列：输入形状为 `[2, 4, 4, 32]`（共 2 张 $4 \times 4$ 图像、每像素 32 通道），从 `coord = [0, 1, 3, 0]`（Batch 0 的 $H=1, W=3$）出发连续加载 16 个像素，TMA 硬件会自动从 Batch 0 末尾无缝回绕进入 Batch 1。

```python
def run_tma_im2col_multi_batch():
    # Input: [2, 4, 4, 32] - 2 batches of 4x4 images (32 pixels total)
    # Values 1-32 for easy tracking
    inp = torch.arange(1, 33, device="cuda", dtype=torch.float32).unsqueeze(1).repeat(1, 32).reshape(2, 4, 4, 32)
    out = torch.zeros(16, 32, device="cuda", dtype=torch.float32)

    block_shape = [16, 32]  # load 16 pixels
    layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)

    in_desc = TensorDescriptorIm2Col.from_tensor(
        inp,
        block_shape,
        layout,
        padding="zero",
        element_strides=[1, 1, 1, 1],
        pixel_box_lower_corner=[0, 0],
        pixel_box_upper_corner=[0, 0],
    )
    out_desc = TensorDescriptor.from_tensor(out, block_shape, layout)

    # coord=[0, 1, 3, 0] - start from batch 0, H=1, W=3, C=0
    # This is pixel index 1*4 + 3 = 7 in batch 0
    tma_im2col_kernel[(1, )](in_desc, out_desc, 0, 1, 3, 0, 0, 0, num_warps=1)

    print("Example 4: Loading across multiple batches")
    print("Input shape: [2, 4, 4, 32] (2 batches of 4x4 images)")
    print("Starting at: batch=0, H=1, W=3 (pixel 8 in input)")
    print("\nLoaded data (pixel_id, value):")
    for pixel_id in range(16):
        value = int(out[pixel_id, 0].item())
        print(f"  pixel {pixel_id:2d}: value {value:2d}")

    # Expected: values 8-16 from batch 0, then 17-23 from batch 1
    expected = torch.tensor([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], device="cuda",
                            dtype=torch.float32)
    torch.testing.assert_close(out[:, 0], expected, atol=0, rtol=0)


@pytest.mark.skipif(not t7.is_hopper_or_newer(), reason="Requires Hopper")
def test_tma_im2col_multi_batch():
    run_tma_im2col_multi_batch()
```

### 示例 4 机制解析

- **配置**：输入 `[2, 4, 4, 32]`（2 组 $4 \times 4$ 图像），`block_shape = [16, 32]`，起始坐标 `coord = [0, 1, 3, 0]`。
- **输入布局与被访问像素标注（数值 `1`–`32`）**：

```text
Batch 0 (4x4):                      Batch 1 (4x4):
[x] = accessed pixel                 [x] = accessed pixel

     W=0  W=1  W=2  W=3                  W=0  W=1  W=2  W=3
    +----+----+----+----+              +----+----+----+----+
H=0 |  1 |  2 |  3 |  4 |          H=0 |[17]|[18]|[19]|[20]|
    +----+----+----+----+              +----+----+----+----+
H=1 |  5 |  6 |  7 | [8]| <-start  H=1 |[21]|[22]|[23]| 24 |
    +----+----+----+----+              +----+----+----+----+
H=2 |[ 9]|[10]|[11]|[12]|          H=2 | 25 | 26 | 27 | 28 |
    +----+----+----+----+              +----+----+----+----+
H=3 |[13]|[14]|[15]|[16]|          H=3 | 29 | 30 | 31 | 32 |
    +----+----+----+----+              +----+----+----+----+
```

从 `(N=0, H=1, W=3)` 起按行优先顺序加载 16 个像素的逐元素轨迹：

```text
pixel  0: (N=0, H=1, W=3) -> value 8   (start position)
pixel  1: (N=0, H=2, W=0) -> value 9
pixel  2: (N=0, H=2, W=1) -> value 10
pixel  3: (N=0, H=2, W=2) -> value 11
pixel  4: (N=0, H=2, W=3) -> value 12
pixel  5: (N=0, H=3, W=0) -> value 13
pixel  6: (N=0, H=3, W=1) -> value 14
pixel  7: (N=0, H=3, W=2) -> value 15
pixel  8: (N=0, H=3, W=3) -> value 16  (last pixel in batch 0)
pixel  9: (N=1, H=0, W=0) -> value 17  (wraps to batch 1)
pixel 10: (N=1, H=0, W=1) -> value 18
pixel 11: (N=1, H=0, W=2) -> value 19
pixel 12: (N=1, H=0, W=3) -> value 20
pixel 13: (N=1, H=1, W=0) -> value 21
pixel 14: (N=1, H=1, W=1) -> value 22
pixel 15: (N=1, H=1, W=2) -> value 23
```

**关键洞察**：TMA im2col 从 Batch 0 无缝回绕至 Batch 1，这使得卷积内核可以将多个样本的输出像素打包到同一个 `BLOCK_M` 分块中高效处理。

```python
if __name__ == "__main__":
    run_tma_im2col_multi_batch()
    print("\n" + "=" * 50 + "\n")
```

运行输出：

```text
Example 4: Loading across multiple batches
Input shape: [2, 4, 4, 32] (2 batches of 4x4 images)
Starting at: batch=0, H=1, W=3 (pixel 8 in input)

Loaded data (pixel_id, value):
  pixel  0: value  8
  pixel  1: value  9
  pixel  2: value 10
  pixel  3: value 11
  pixel  4: value 12
  pixel  5: value 13
  pixel  6: value 14
  pixel  7: value 15
  pixel  8: value 16
  pixel  9: value 17
  pixel 10: value 18
  pixel 11: value 19
  pixel 12: value 20
  pixel 13: value 21
  pixel 14: value 22
  pixel 15: value 23

==================================================
```

---

## 示例 5：多批次叠加填充访问边界（Multi-Batch + Padded Boundary）

本示例将多批次加载与空间填充边界结合在一起：配置 `pixel_box_lower_corner = [-1, -1]` 与 `pixel_box_upper_corner = [-1, -1]` 后，**每个 Batch 内部**的访问边界均为 $H \in [-1, 2]$、$W \in [-1, 2]$。从 Batch 0 的 $H=1, W=2$ 开始加载 16 个像素，硬件会在到达 Batch 0 的受限边界终点 `(H=2, W=2)` 后立刻回绕至 Batch 1 的边界起点 `(H=-1, W=-1)` 并自动补零。

```python
def run_tma_im2col_multi_batch_padded():
    # Input: [2, 4, 4, 32] - 2 batches of 4x4 images (32 pixels total)
    inp = torch.arange(1, 33, device="cuda", dtype=torch.float32).unsqueeze(1).repeat(1, 32).reshape(2, 4, 4, 32)
    out = torch.zeros(16, 32, device="cuda", dtype=torch.float32)

    block_shape = [16, 32]
    layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)

    in_desc = TensorDescriptorIm2Col.from_tensor(
        inp,
        block_shape,
        layout,
        padding="zero",
        element_strides=[1, 1, 1, 1],
        pixel_box_lower_corner=[-1, -1],
        pixel_box_upper_corner=[-1, -1],
    )
    out_desc = TensorDescriptor.from_tensor(out, block_shape, layout)

    # coord=[0, 1, 2, 0] - start from batch 0, H=1, W=2, C=0
    tma_im2col_kernel[(1, )](in_desc, out_desc, 0, 1, 2, 0, 0, 0, num_warps=1)

    print("Example 5: Multi-batch with padded access boundary")
    print("Input shape: [2, 4, 4, 32], pixel_box_lower_corner=[-1,-1], "
          "pixel_box_upper_corner=[-1,-1]")
    print("Access boundary per batch: H in [-1, 2], W in [-1, 2]")
    print("Starting at: batch=0, H=1, W=2")
    print("\nLoaded data (pixel_id, value):")
    for pixel_id in range(16):
        value = int(out[pixel_id, 0].item())
        print(f"  pixel {pixel_id:2d}: {value}")

    # Expected: 7, then padding + data pattern as described in documentation
    expected = torch.tensor([7, 0, 9, 10, 11, 0, 0, 0, 0, 0, 17, 18, 19, 0, 21, 22], device="cuda", dtype=torch.float32)
    torch.testing.assert_close(out[:, 0], expected, atol=0, rtol=0)


@pytest.mark.skipif(not t7.is_hopper_or_newer(), reason="Requires Hopper")
def test_tma_im2col_multi_batch_padded():
    run_tma_im2col_multi_batch_padded()
```

### 示例 5 机制解析

- **配置**：输入 `[2, 4, 4, 32]`，`pixel_box_lower_corner = [-1, -1]`，`pixel_box_upper_corner = [-1, -1]`，`coord = [0, 1, 2, 0]`，`offsets = [0, 0]`。
- **每批次访问边界**：$\text{Lower} = [-1, -1] + [0, 0] = [-1, -1]$，$\text{Upper} = [3, 3] + [-1, -1] + [0, 0] = [2, 2]$，即每张图内部均遍历 $H \in [-1, 2], W \in [-1, 2]$ 的平移 $4 \times 4$ 区域。

各批次原始数据与访问窗口对照：

```text
Batch 0 - Original 4x4 tensor:     Batch 0 - Access boundary H in [-1,2], W in [-1,2]:
[x] = accessed pixel                [x] = accessed pixel, [0] = accessed padding

     W=0  W=1  W=2  W=3                 W=-1  W=0  W=1  W=2
    +----+----+----+----+              +----+----+----+----+
H=0 |  1 |  2 |  3 |  4 |          H=-1|  0 |  0 |  0 |  0 |
    +----+----+----+----+              +----+----+----+----+
H=1 |  5 |  6 | [7]|  8 |          H=0 |  0 |  1 |  2 |  3 |
    +----+----+----+----+              +----+----+----+----+
H=2 | [9]|[10]|[11]| 12 |          H=1 |  0 |  5 |  6 | [7]| <-start
    +----+----+----+----+              +----+----+----+----+
H=3 | 13 | 14 | 15 | 16 |          H=2 | [0]| [9]|[10]|[11]|
    +----+----+----+----+              +----+----+----+----+

Batch 1 - Original 4x4 tensor:     Batch 1 - Access boundary H in [-1,2], W in [-1,2]:
[x] = accessed pixel                [x] = accessed pixel, [0] = accessed padding

     W=0  W=1  W=2  W=3                 W=-1  W=0  W=1  W=2
    +----+----+----+----+              +----+----+----+----+
H=0 |[17]|[18]|[19]| 20 |          H=-1| [0]| [0]| [0]| [0]| <- accessed padding
    +----+----+----+----+              +----+----+----+----+
H=1 |[21]|[22]| 23 | 24 |          H=0 | [0]|[17]|[18]|[19]|
    +----+----+----+----+              +----+----+----+----+
H=2 | 25 | 26 | 27 | 28 |          H=1 | [0]|[21]|[22]| 23 |
    +----+----+----+----+              +----+----+----+----+
H=3 | 29 | 30 | 31 | 32 |          H=2 |  0 | 25 | 26 | 27 |
    +----+----+----+----+              +----+----+----+----+
```

从 `(N=0, H=1, W=2)`（值 `7`）开始的 16 个像素加载顺序：

```text
pixel  0: (N=0, H=1, W=2) -> value 7   (start position)
pixel  1: (N=0, H=2, W=-1) -> value 0  (padded, W=-1)
pixel  2: (N=0, H=2, W=0) -> value 9
pixel  3: (N=0, H=2, W=1) -> value 10
pixel  4: (N=0, H=2, W=2) -> value 11
pixel  5: (N=1, H=-1, W=-1) -> value 0 (wraps to batch 1, padded)
pixel  6: (N=1, H=-1, W=0) -> value 0  (padded)
pixel  7: (N=1, H=-1, W=1) -> value 0  (padded)
pixel  8: (N=1, H=-1, W=2) -> value 0  (padded)
pixel  9: (N=1, H=0, W=-1) -> value 0  (padded)
pixel 10: (N=1, H=0, W=0) -> value 17
pixel 11: (N=1, H=0, W=1) -> value 18
pixel 12: (N=1, H=0, W=2) -> value 19
pixel 13: (N=1, H=1, W=-1) -> value 0  (padded)
pixel 14: (N=1, H=1, W=0) -> value 21
pixel 15: (N=1, H=1, W=1) -> value 22
```

**关键洞察**：访问边界针对**每个 Batch 独立生效**。当遍历回绕到下一个 Batch 时，硬件会自动重置回该 Batch 的边界盒起点，并将 `H=-1` 或 `W=-1` 的越界区域自动补零。这一特性对卷积极其关键——它让单个计算分块能够无缝跨越图像边界连续读取合法像素与对应的零填充。

```python
if __name__ == "__main__":
    run_tma_im2col_multi_batch_padded()
    print("\n" + "=" * 50 + "\n")
```

运行输出：

```text
Example 5: Multi-batch with padded access boundary
Input shape: [2, 4, 4, 32], pixel_box_lower_corner=[-1,-1], pixel_box_upper_corner=[-1,-1]
Access boundary per batch: H in [-1, 2], W in [-1, 2]
Starting at: batch=0, H=1, W=2

Loaded data (pixel_id, value):
  pixel  0: 7
  pixel  1: 0
  pixel  2: 9
  pixel  3: 10
  pixel  4: 11
  pixel  5: 0
  pixel  6: 0
  pixel  7: 0
  pixel  8: 0
  pixel  9: 0
  pixel 10: 17
  pixel 11: 18
  pixel 12: 19
  pixel 13: 0
  pixel 14: 21
  pixel 15: 22

==================================================
```

---

## 基于 TMA im2col 的隐式 GEMM（Implicit GEMM）

**显式 im2col（Explicit im2col）**会在显存中物理构造出展开后的矩阵 $\mathbf{A}$。该方法逻辑简单，但会造成严重的显存容量与带宽浪费：由于相邻滑动窗口存在大量重叠，输入元素被反复拷贝——对于 $R \times S$ 卷积核，每个输入元素最多会被复制 $R \times S$ 份！

**隐式 GEMM（Implicit GEMM）**完全避免在全局显存中物化矩阵 $\mathbf{A}$，而是在 GEMM 的 $K$ 维归约循环中，针对每个卷积核位置 $(r, s)$ 和通道分块实时计算输入地址。在 Hopper 及更新一代 GPU 上，TMA 提供的专用 **im2col 模式** 将这一地址生成过程彻底硬件化：我们只需在宿主机端配置一个 `TensorDescriptorIm2Col`（详见下方启动器），内核中每次 TMA 加载只需传入卷积核偏移量 `[r, s]` 以指定收集哪个采样点，TMA 硬件便自动完成输出位置步长跨步、越界零填充以及跨批次边界回绕，**完全消除了寄存器级的索引算术开销**。

### 算法伪代码

```text
# GEMM dimensions
M = N * out_h * out_w        # output spatial positions
N_gemm = Co                  # output channels
K = R * S * Ci               # reduction dimension

for each M-tile (output positions):
    for each N-tile (output channels):
        acc = zeros(BLOCK_M, BLOCK_N)

        for r in range(R):                  # filter height
            for s in range(S):              # filter width
                for ci_block in range(Ci // BLOCK_K):
                    # Input tile via TMA im2col:
                    # input[batch, out_y*stride+r-pad, out_x*stride+s-pad, ci_block*BLOCK_K:...]
                    tma.async_load_im2col(...)
                    A_tile = a_smem         # [BLOCK_M, BLOCK_K]

                    # Weight tile via standard TMA:
                    # weight[co_start:..., r, s, ci_block*BLOCK_K:...]
                    tma.async_load(...)
                    B_tile = b_smem         # [BLOCK_N, BLOCK_K]

                    # Matrix multiply-accumulate (details omitted here)
                    acc += A_tile @ B_tile^T

        # Store output tile via TMA
        tma.async_store(...)
```

**核心要点**：我们从不在显存中物化完整的 im2col 矩阵；输入分块的地址生成与收集完全在 $K$ 维循环内部通过硬件 `tma.async_load_im2col` 动态完成。

---

## Gluon 隐式 GEMM 卷积内核实现

下面的 Gluon 代码实现了一个单缓冲（Single-Buffered）的隐式 GEMM 二维卷积内核。除了将尾声写回逻辑提取为辅助函数 `store_output_tile` 以及将坐标分解与初始化模块化外，主循环保持清晰直白，便于自顶向下完整追踪 im2col 算法执行流。

通过复用 `07-persistence.py` 中的 `MMAImpl` 抽象类，同一份内核无需任何代码改动即可在 **Hopper**（WGMMA，累加器驻留寄存器堆）与 **Blackwell**（`tcgen05`，累加器驻留张量内存 TMEM）上无缝运行。

本节卷积张量布局约定如下：
- **输入（Input）**：NHWC 布局 `[N, H, W, Ci]`
- **权重（Weight）**：`[Co, R, S, Ci]`（输出通道在最外维，输入通道在最内维）
- **输出（Output）**：NHWC 布局 `[N, out_h, out_w, Co]`

```python
@gluon.jit
def decompose_m_offset(pid_m, BLOCK_M: ttgl.constexpr, out_h, out_w):
    """Map M-tile index to (offs_m, batch, out_y, out_x) for TMA im2col coordinates."""
    offs_m = pid_m * BLOCK_M
    batch_id = offs_m // (out_h * out_w)
    m_residual = offs_m % (out_h * out_w)
    out_y = m_residual // out_w
    out_x = m_residual % out_w
    return offs_m, batch_id, out_y, out_x


@gluon.jit
def init_accumulator(in_desc, weight_desc, MMAImpl, dtype, BLOCK_M: ttgl.constexpr, BLOCK_N: ttgl.constexpr,
                     num_warps: ttgl.constexpr):
    """Allocate shared-memory tiles, MMA accumulator, and TMA barrier."""
    a_smem = ttgl.allocate_shared_memory(dtype, in_desc.block_shape, in_desc.layout)
    b_smem = ttgl.allocate_shared_memory(dtype, weight_desc.block_shape, weight_desc.layout)
    mma = MMAImpl.initialize(dtype, BLOCK_M, BLOCK_N, num_warps)
    tma_bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(tma_bar, count=1)
    return a_smem, b_smem, mma, tma_bar


@gluon.jit
def store_output_tile(mma, dtype, out_desc, offs_m, offs_n):
    """Wait for the final MMA, downcast, and write the output tile via TMA."""
    mma = mma.wait_num_outstanding(0)
    acc, mma = mma.take_result()
    c_smem = ttgl.allocate_shared_memory(dtype, out_desc.block_shape, out_desc.layout)
    c_smem.store(acc.to(dtype))
    fence_async_shared()
    tma.async_store(out_desc, [offs_m, offs_n], c_smem)
    tma.store_wait(pendings=0, deps=[c_smem])


@gluon.jit
def conv2d_im2col_kernel(
    in_desc,
    weight_desc,
    out_desc,
    R,
    S,
    Ci,
    out_h,
    out_w,
    pad_h,
    pad_w,
    stride_h: ttgl.constexpr,
    stride_w: ttgl.constexpr,
    MMAImpl: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_N: ttgl.constexpr,
    BLOCK_K: ttgl.constexpr,
    num_warps: ttgl.constexpr,
):
    """
    Implicit GEMM convolution kernel using TMA im2col + MMA.
    Works on both Hopper (WGMMA) and Blackwell (tcgen05) via MMAImpl.
    """
    dtype: ttgl.constexpr = in_desc.dtype

    # for each M-tile / N-tile:
    pid_m, pid_n = ttgl.program_id(0), ttgl.program_id(1)
    offs_m, batch_id, out_y, out_x = decompose_m_offset(pid_m, BLOCK_M, out_h, out_w)

    # acc = zeros(BLOCK_M, BLOCK_N)
    a_smem, b_smem, mma, tma_bar = init_accumulator(in_desc, weight_desc, MMAImpl, dtype, BLOCK_M, BLOCK_N, num_warps)
    phase = 0

    # for r in range(R): for s in range(S): for ci_blk in range(ceil(Ci/BLOCK_K))
    # When Ci is not a multiple of BLOCK_K, last channel block is partial; TMA zero-fills OOB.
    ci_num_blocks = ttgl.cdiv(Ci, BLOCK_K)
    total_k_iters = R * S * ci_num_blocks
    for k_iter in range(total_k_iters):
        ci_block, rs_idx = k_iter % ci_num_blocks, k_iter // ci_num_blocks
        r, s = rs_idx // S, rs_idx % S

        # A = load_input[batch, oh*stride+r-pad, ow*stride+s-pad, ci_blk*BLOCK_K:…]
        # Equivalent TMA-im2col mapping:
        #   coord   = [batch_id, out_y*stride_h-pad_h, out_x*stride_w-pad_w, ci_block*BLOCK_K]
        #   offsets = [r, s]
        # TMA applies offsets to the spatial coords, so start is:
        #   [batch_id, out_y*stride_h-pad_h+r, out_x*stride_w-pad_w+s, ci_block*BLOCK_K]
        # The input tiles are single-buffered. Wait for the previous MMA to
        # finish reading them before overwriting them with the next TMA loads.
        mma = mma.wait_num_outstanding(0)
        mbarrier.expect(tma_bar, in_desc.block_type.nbytes + weight_desc.block_type.nbytes)
        tma.async_load_im2col(
            in_desc,
            [batch_id, out_y * stride_h - pad_h, out_x * stride_w - pad_w, ci_block * BLOCK_K],
            [r.to(tl.int16), s.to(tl.int16)],
            tma_bar,
            a_smem,
        )
        # B = load_weight[co_start:…, k_offset:k_offset+BLOCK_K].  Uses Ci (not
        # ci_num_blocks*BLOCK_K) as the per-(r,s) stride so offsets stay aligned with the
        # flat (Co, R*S*Ci) layout.  When the last ci block bleeds into the next (r,s)
        # group, those weight elements are multiplied by zero-filled input channels (TMA
        # zero-fills input channels past Ci), so the result is still correct.
        k_offset = r * S * Ci + s * Ci + ci_block * BLOCK_K
        tma.async_load(weight_desc, [pid_n * BLOCK_N, k_offset], tma_bar, b_smem)
        mbarrier.wait(tma_bar, phase=phase)

        # acc += A @ B^T
        mma = mma.issue_async_mma(a_smem, b_smem.permute((1, 0)))

        phase ^= 1

    mbarrier.invalidate(tma_bar)

    # store output[...] = acc
    store_output_tile(mma, dtype, out_desc, offs_m, pid_n * BLOCK_N)
```

### 内核关键实现细节注解

- **非对齐通道数 `Ci` 的边界正确性**：当 `Ci` 不是 `BLOCK_K` 的整数倍时，最后一个通道块是不完整的。此时 `in_desc` 会由 TMA 硬件对超出 `Ci` 的通道自动补零；权重索引 `k_offset = r * S * Ci + s * Ci + ci_block * BLOCK_K` 仍然以真实 `Ci` 作为每个 `(r, s)` 组的步幅，以对齐展平的 `[Co, R * S * Ci]` 内存排布。即便末尾块的部分权重元素跨入了下一个 `(r, s)` 分组，它们在乘加中对应的输入通道已被 TMA 填零，因此最终乘累加结果依然严格正确。
- **单缓冲同步约束**：由于 `a_smem` 与 `b_smem` 为单缓冲，每次发射新的 TMA 加载前都必须先调用 `mma = mma.wait_num_outstanding(0)`，确保上一轮异步 MMA 已经读完共享内存操作数后再覆写。

---

## 宿主机端启动器（Host-Side Launcher）

宿主机启动器负责配置三个 TMA 描述符（输入的 `TensorDescriptorIm2Col`、权重的标准 2D `TensorDescriptor` 以及输出的标准 2D `TensorDescriptor`）并启动卷积内核。最核心的环节是根据卷积几何参数精确计算 `pixel_box_lower_corner`、`pixel_box_upper_corner` 与 `element_strides`：

- `block_shape = [BLOCK_M, BLOCK_K]`：每次异步拷贝收集 `BLOCK_M` 个输出空间位置 × `BLOCK_K` 个输入通道。
- `element_strides = [1, stride, stride, 1]`：TMA 在 $H/W$ 维度上以卷积步长 `stride` 跨步遍历连续的输出位置。
- `pixel_box_lower_corner = [-padding, -padding]` 与 `pixel_box_upper_corner = [upper_h, upper_w]`：定义每个 Batch 内 TMA 遍历的空间窗口，确保每个 Batch 恰好覆盖 `out_h * out_w` 个输出像素，其中：
  $$\text{window\_h} = (\text{out\_h} - 1) \cdot \text{stride} + 1, \qquad \text{upper\_h} = \text{window\_h} - H - \text{padding}$$
- `padding = "zero"`：越界读取（来自卷积填充）自动返回 `0`。
- `t7.select_mma_impl()` 自动根据当前 GPU 架构选择对应的 MMA 后端：Hopper（SM 9.x）选择 `WGMMA`，Blackwell（SM 10.x）选择 `MMAv5`。

```python
def conv2d_tma_im2col(input_nhwc, weight, stride=1, padding=0, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4):
    """
    2D convolution using TMA im2col + MMA (Hopper / Blackwell).

    Args:
        input_nhwc: [N, H, W, Ci] in NHWC format, float16
        weight:     [Co, R, S, Ci] filter tensor, float16
        stride:     convolution stride (default: 1)
        padding:    convolution padding (default: 0)
    """
    MMAImpl = t7.select_mma_impl()
    assert MMAImpl is not None, "conv2d_tma_im2col requires a Hopper or Blackwell GPU"

    N, H, W, Ci = input_nhwc.shape
    Co, R, S, Ci_w = weight.shape
    assert Ci == Ci_w, "Channel mismatch"
    assert stride > 0, f"stride must be positive, got {stride}"
    assert padding >= 0, f"padding must be non-negative, got {padding}"
    # Ci may be any positive value; when not divisible by BLOCK_K, last tile is partial (TMA zero-fills OOB).

    out_h = (H + 2 * padding - R) // stride + 1
    out_w = (W + 2 * padding - S) // stride + 1
    assert out_h > 0 and out_w > 0, (f"Invalid convolution geometry: out_h={out_h}, out_w={out_w}, "
                                     f"H={H}, W={W}, R={R}, S={S}, stride={stride}, padding={padding}")
    M_GEMM = N * out_h * out_w
    N_GEMM = Co

    output = torch.empty(M_GEMM, Co, device=input_nhwc.device, dtype=input_nhwc.dtype)

    # ── TMA im2col descriptor for input ──────────────────────────────────
    # This configures TMA's hardware im2col mode on the [N, H, W, Ci]
    # input tensor. Key parameters:
    #
    #   block_shape  = [BLOCK_M, BLOCK_K]
    #       BLOCK_M output positions x BLOCK_K channels per async copy.
    #
    #   element_strides = [1, stride, stride, 1]
    #       TMA steps by `stride` in H/W between consecutive output
    #       positions, matching the convolution stride.
    #
    #   pixel_box_{lower,upper}_corner
    #       Defines the spatial window that TMA traverses per batch.
    #       The window must cover exactly out_h * out_w pixels:
    #         window_h = (out_h - 1) * stride + 1
    #         upper_h  = window_h - H - padding
    #       Lower corner is [-padding, -padding].
    #
    #   padding = "zero"
    #       Out-of-bounds reads (from conv padding) return 0 automatically.
    #
    upper_h = (out_h - 1) * stride + 1 - H - padding
    upper_w = (out_w - 1) * stride + 1 - W - padding

    input_block_shape = [BLOCK_M, BLOCK_K]
    input_layout = ttgl.NVMMASharedLayout.get_default_for(input_block_shape, ttgl.float16)
    in_desc = TensorDescriptorIm2Col.from_tensor(
        input_nhwc,
        input_block_shape,
        input_layout,
        padding="zero",
        element_strides=[1, stride, stride, 1],
        pixel_box_lower_corner=[-padding, -padding],
        pixel_box_upper_corner=[upper_h, upper_w],
    )

    # ── TMA descriptor for weight ────────────────────────────────────────
    # Reshape weight [Co, R, S, Ci] -> [Co, R*S*Ci] for standard 2D TMA
    weight_2d = weight.reshape(Co, R * S * Ci)
    weight_block_shape = [BLOCK_N, BLOCK_K]
    weight_layout = ttgl.NVMMASharedLayout.get_default_for(weight_block_shape, ttgl.float16)
    weight_desc = TensorDescriptor.from_tensor(weight_2d, weight_block_shape, weight_layout)

    # ── TMA descriptor for output ────────────────────────────────────────
    # Output is [M_GEMM, Co] (flattened spatial dims).
    out_block_shape = [BLOCK_M, BLOCK_N]
    out_layout = ttgl.NVMMASharedLayout.get_default_for(out_block_shape, ttgl.float16)
    out_desc = TensorDescriptor.from_tensor(output, out_block_shape, out_layout)

    # ── Launch kernel ────────────────────────────────────────────────────
    grid = (triton.cdiv(M_GEMM, BLOCK_M), triton.cdiv(N_GEMM, BLOCK_N))
    conv2d_im2col_kernel[grid](
        in_desc,
        weight_desc,
        out_desc,
        R,
        S,
        Ci,
        out_h,
        out_w,
        padding,
        padding,
        stride,
        stride,
        MMAImpl=MMAImpl,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=num_warps,
    )
    return output.reshape(N, out_h, out_w, Co)
```

---

## 参数化单元测试与端到端演示

下方测试覆盖了不同批次大小（`N=1, 4`）、通道数（含 `BLOCK_K=64` 的整倍数 `64` 与非整倍数 `96`）、卷积核尺寸（$3 \times 3$ 与 $1 \times 1$）、步长（`1, 2`）以及填充（`0, 1`），并与 PyTorch 官方 `torch.nn.functional.conv2d`（先转换为 NCHW/OIHW 布局再对比 NHWC 输出）进行精度核验：

```python
@pytest.mark.parametrize("N", [1, 4])
@pytest.mark.parametrize("H,W", [(16, 16)])
@pytest.mark.parametrize("Ci,Co", [(64, 64), (96, 96)])
@pytest.mark.parametrize("R,S", [(3, 3), (1, 1)])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.skipif(not t7.is_hopper_or_newer(), reason="Requires Hopper or newer GPU (SM 9.x+)")
def test_conv2d_tma_im2col(N, H, W, Ci, Co, R, S, stride, padding):
    torch.manual_seed(0)
    x_nhwc = torch.randn(N, H, W, Ci, device="cuda", dtype=torch.float16)
    w_co_r_s_ci = torch.randn(Co, R, S, Ci, device="cuda", dtype=torch.float16)

    # Our kernel
    triton_out = conv2d_tma_im2col(x_nhwc, w_co_r_s_ci, stride=stride, padding=padding)

    # PyTorch reference (input NCHW, weight OIHW)
    x_nchw = x_nhwc.permute(0, 3, 1, 2).contiguous()
    w_oihw = w_co_r_s_ci.permute(0, 3, 1, 2).contiguous()
    torch_out = torch.nn.functional.conv2d(x_nchw, w_oihw, stride=stride, padding=padding)
    torch_out_nhwc = torch_out.permute(0, 2, 3, 1)
    torch.testing.assert_close(triton_out, torch_out_nhwc, atol=1e-2, rtol=1e-2)
```

端到端脚本运行入口与验证输出：

```python
if __name__ == "__main__":
    # Conv2d demo
    torch.manual_seed(0)
    N, H, W, Ci, Co, R, S = 4, 16, 16, 64, 64, 3, 3
    stride, padding = 1, 1

    x_nhwc = torch.randn(N, H, W, Ci, device="cuda", dtype=torch.float16)
    w_co_r_s_ci = torch.randn(Co, R, S, Ci, device="cuda", dtype=torch.float16)

    triton_out = conv2d_tma_im2col(x_nhwc, w_co_r_s_ci, stride=stride, padding=padding)

    # Compare with PyTorch (input NCHW, weight OIHW)
    x_nchw = x_nhwc.permute(0, 3, 1, 2).contiguous()
    w_oihw = w_co_r_s_ci.permute(0, 3, 1, 2).contiguous()
    torch_out = torch.nn.functional.conv2d(x_nchw, w_oihw, stride=stride, padding=padding)
    torch_out_nhwc = torch_out.permute(0, 2, 3, 1)

    max_err = (triton_out - torch_out_nhwc).abs().max().item()
    print(f"Conv2d: N={N}, H={H}, W={W}, Ci={Ci}, Co={Co}, R={R}, S={S}, "
          f"stride={stride}, pad={padding}")
    print(f"Output shape: {list(triton_out.shape)}")
    print(f"Max absolute error vs PyTorch: {max_err:.6f}")
    print("PASSED!" if max_err < 0.02 else "FAILED!")
```

实测输出：

```text
Conv2d: N=4, H=16, W=16, Ci=64, Co=64, R=3, S=3, stride=1, pad=1
Output shape: [4, 16, 16, 64]
Max absolute error vs PyTorch: 0.000000
PASSED!
```

---

## 本节总结

本教程系统梳理了以下五大工程要点：

1. **TMA im2col 基础机制**：掌握了 `TensorDescriptorIm2Col` 的关键参数（`pixel_box_lower_corner`、`pixel_box_upper_corner`、`element_strides`、`padding`）如何在 4D NHWC 张量上控制空间访问边界，并处理填充区域、偏移平移与多批次连续回绕。
2. **卷积转 GEMM**：通过 im2col 变换将每个滑动窗口局部块重排为矩阵的行，把二维卷积归约为标准矩阵乘法。
3. **隐式 GEMM**：不在显存中物化展开后的 im2col 矩阵，而是在 GEMM 的 $K$ 维归约循环中实时生成输入地址，大幅节省显存容量与带宽。
4. **硬件 TMA im2col 加速**：Hopper 与 Blackwell 架构的 TMA 硬件原生支持 im2col 地址计算，消除了软件索引算术带来的寄存器压力；开发者只需在描述符中配置步长、填充和像素边界盒，其余搬运、边界判断与零填充全部由 TMA 硬件自动接管。
5. **基于统一 MMA 抽象的跨代单一内核**：借助 `07-persistence.py` 中的 `WGMMA` / `MMAv5` 统一接口，单一卷积内核即可同时覆盖 Hopper 与 Blackwell 架构。该抽象层自动接管：
   - 累加器分配（Hopper 驻留寄存器，Blackwell 驻留张量内存 TMEM）；
   - MMA 屏障管理；
   - 异步 MMA 发射与完成等待。
   内核主体仅需关注 TMA 加载与四个统一 MMA 接口：`initialize`、`issue_async_mma`、`wait_num_outstanding` 与 `take_result`。

> 若需进一步研究包含 **Warp Specialization（线程束特化）** 与 **多级异步流水线（Pipelining）** 的生产级高性能卷积实现，请参阅 Triton 官方仓库中的 `examples/gluon/02-convolution.py`。
