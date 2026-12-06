在深度学习与科学计算的 GPU 执行栈中，通用矩阵乘法（GEMM，$C_{M \times N} = A_{M \times K} B_{K \times N}$）占据了训练与推理阶段 **70%–90%** 的总算力时间。与前两篇教程中受限于显存带宽（Memory-Bound）的 Vector Add 与 Fused Softmax 不同，GEMM 是典型的**计算密集型（Compute-Bound）**算子——前提是你的分块策略与调度顺序能把片外 HBM 带宽压力彻底压制到 Tensor Core 算力拐点之下。本精学指南将从 Roofline 算术强度出发，逐层拆解 **L2 Cache Swizzling 复用数学推导**、**二维指针广播与编译器对齐提示**、**K 维多级软件流水线与 Tensor Core 指令降级**，以及 **Autotune 硬件资源约束建模**。

---

## 1. 全栈定位与 Roofline 算术强度分析

为什么一个朴素的三重循环 GEMM 只能跑到 GPU 峰值算力的不到 5%，而经过二维分块（2D Tiling）与 L2 分组调度的 Triton 内核可以逼近 cuBLAS 的 240+ TFLOPS？核心在于**多级存储层次（HBM → L2 Cache → Shared Memory/SRAM → Register File）的数据复用倍数**。

### 1.1 全局与分块级算术强度（Arithmetic Intensity）

对于 $C = A \times B$（$A \in \mathbb{R}^{M \times K}$，$B \in \mathbb{R}^{K \times N}$，$C \in \mathbb{R}^{M \times N}$，输入元素字节宽 $b_{\text{in}}$，输出元素字节宽 $b_{\text{out}}$）：

- **总浮点运算量**：$2MNK$ FLOPs（每个输出元素执行 $K$ 次乘加 FMA，计 2 FLOPs）。
- **片上单 Tile（$B_M \times B_N$ 输出块）在 K 维每步的访存与计算**：
  - 每步加载 $A$ 子块 $[B_M, B_K]$ 与 $B$ 子块 $[B_K, B_N]$，访存量为 $(B_M B_K + B_K B_N) \cdot b_{\text{in}}$ 字节。
  - 每步在 Tensor Core 上执行 $2 B_M B_N B_K$ FLOPs。
  - 因此，单个 CTA（Program 实例）相对于 L2/HBM 的**分块算术强度（Tile Arithmetic Intensity）**为：

$$\text{AI}_{\text{tile}} = \frac{2 B_M B_N B_K}{(B_M B_K + B_K B_N) \cdot b_{\text{in}}} = \frac{2}{b_{\text{in}} \left(\frac{1}{B_N} + \frac{1}{B_M}\right)} = \frac{2 B_M B_N}{b_{\text{in}} (B_M + B_N)}$$

注意到分子分母中的 $B_K$ 恰好约去！这个简洁的等式揭示了两条核心硬件规律：

1. **大输出 Tile 决定是否进入 Compute-Bound**：以 NVIDIA A100（FP16 Tensor Core 峰值 $312\text{ TFLOPS}$，HBM2e 带宽 $2.0\text{ TB/s}$，Roofline 拐点 $\text{AI}^* = 312 / 2.0 = 156\text{ FLOPs/Byte}$）为例。当 $b_{\text{in}} = 2$（FP16）：
   - 若取小分块 $B_M = B_N = 32$，则 $\text{AI}_{\text{tile}} = 16\text{ FLOPs/Byte} \ll 156$，算子彻底沦为 HBM 带宽瓶颈！
   - 若取大分块 $B_M = 128, B_N = 256$，则 $\text{AI}_{\text{tile}} = \frac{2 \times 128 \times 256}{2 \times (128 + 256)} = 85.3\text{ FLOPs/Byte}$。**单靠单 CTA 的片上 SMEM 复用（85.3）仍低于 A100 的 HBM Roofline 拐点（156）**！
2. **跨 CTA 的 L2 Cache 复用是冲过 156 FLOPs/Byte 拐点的最后一公里**：由于单个 CTA 的共享内存与寄存器容量受限，无法把 $B_M, B_N$ 无限做大（如 $512 \times 512$），因此必须让**同时驻留在所有 SM 上并发执行的数十至上百个 CTA 在 L2 Cache 层级共享同一批 $A$ 行条带和 $B$ 列条带**，从而把真正的 HBM 读取流量再降低 $3\times\text{--}8\times$！

<div class="callout" markdown="1">
**系统架构视角：为什么单 CTA 分块还不够？**
在 A100 上，即使取 $B_M=128, B_N=256$，单 CTA 算术强度也只有 $85.3\text{ FLOPs/Byte}$，而 A100 的 FP16 算力/HBM 带宽比高达 $156\text{ FLOPs/Byte}$。只有把多个并发 CTA 聚集在 $C$ 的二维局部子区域内，使它们从 L2 Cache（A100 拥有 40 MB L2，带宽约 $5\text{ TB/s}$）命中彼此读取的 $A, B$ 分块，才能将有效 HBM 算术强度推升至 $300+\text{ FLOPs/Byte}$，真正吃满 Tensor Core 流水线。
</div>

---

## 2. L2 Cache Swizzling 分组调度：精确数学推导与交互模拟

### 2.1 行优先（$G=1$）与分组重排（`GROUP_SIZE_M = G`）的复用公式推导

设矩阵按分块尺寸划分为 $M_{\text{blk}} = \lceil M / B_M \rceil$ 行、$N_{\text{blk}} = \lceil N / B_N \rceil$ 列，沿 $K$ 维共有 $K_{\text{blk}} = \lceil K / B_K \rceil$ 步。假设 GPU 在同一时间窗口（例如一个 SM 执行波次 Wave）内并发调度了 $W$ 个连续编号的 Program（$\text{pid} = 0, 1, \dots, W-1$），且 $W \le N_{\text{blk}}$（或在一个完整分组宽度内）。

1. **朴素行优先调度（Row-Major，$G = 1$）**：
   - 这 $W$ 个 Program 全部落在第 $0$ 块行（$\text{pid}_m = 0$），横跨 $W$ 个不同的块列（$\text{pid}_n = 0, 1, \dots, W-1$）。
   - 沿整个 $K$ 维，它们共同需要从 HBM 加载到 L2 的**去重分块数**为：
     - $A$：$1$ 个块行，即 $1 \times K_{\text{blk}}$ 块；
     - $B$：$W$ 个块列，即 $W \times K_{\text{blk}}$ 块。
   - 总去重加载块数：

$$L_{\text{row}}(W) = (1 + W) \cdot K_{\text{blk}}$$

2. **超级分组调度（Grouped Swizzle，$\text{GROUP\_SIZE\_M} = G$）**：
   - 假设 $G \mid W$ 且 $W / G \le N_{\text{blk}}$。由于组内按**列优先（Column-Major）**编号，前 $W$ 个 Program 紧密填充在 $C$ 中一个高 $G$、宽 $W/G$ 的二维矩形子网格内！
   - 沿整个 $K$ 维，它们共同需要从 HBM 加载到 L2 的去重分块数为：
     - $A$：$G$ 个块行，即 $G \times K_{\text{blk}}$ 块；
     - $B$：$W / G$ 个块列，即 $(W / G) \times K_{\text{blk}}$ 块。
   - 总去重加载块数：

$$L_{\text{group}}(G; W) = \left(G + \frac{W}{G}\right) \cdot K_{\text{blk}}$$

将官方示例参数（$M_{\text{blk}} = N_{\text{blk}} = K_{\text{blk}} = 9$，并发窗口 $W = 9$）代入：
- **行优先（$G=1$）**：$L_{\text{row}}(9) = (1 + 9) \times 9 = 9 + 81 = \mathbf{90}$ 块；
- **分组重排（$G=3$）**：$L_{\text{group}}(3; 9) = (3 + 9/3) \times 9 = 27 + 27 = \mathbf{54}$ 块。
- **L2/HBM 流量缩减率**：$(90 - 54) / 90 = \mathbf{40\%}$！

![行优先调度（9+81=90 块）与分组调度（27+27=54 块）在 9×9 分块矩阵乘法中的 L2 缓存数据复用对比](/assets/images/grouped_vs_row_major_ordering.png)

### 2.2 一般非正方形分块下的最优长宽比推导

在实际的 Autotune 配置中，分块往往不是正方形（例如 $B_M = 128, B_N = 256$）。此时每个 $A$ 块与每个 $B$ 块的字节数并不相等，真正应当最小化的是**字节加载总量** $V(G)$ 而非单纯的块数：

$$V(G) = b_{\text{in}} \cdot K \cdot \left(G \cdot B_M + \frac{W}{G} \cdot B_N\right)$$

对 $G$ 求导并令一阶导数为零（或直接应用算术-几何平均不等式 AM-GM）：

$$\frac{dV}{dG} = b_{\text{in}} K \left(B_M - \frac{W B_N}{G^2}\right) = 0 \implies G^* = \sqrt{W \cdot \frac{B_N}{B_M}}$$

代回可知，在最优点 $G^*$ 处必然满足：

$$G^* B_M = \left(\frac{W}{G^*}\right) B_N = \sqrt{W B_M B_N}$$

也就是说：**最优 L2 复用发生在并发窗口在输出矩阵 $C$ 上所覆盖的像素/元素区域呈几何正方形（而非分块个数呈正方形）之时！**

以 A100（108 个 SM，单波次并发 $W \approx 108$ 个 CTA）为例：
- 若 $B_M = B_N = 128$，则 $G^* = \sqrt{108} \approx 10.4$，取 2 的幂次近似即为 `GROUP_SIZE_M = 8`；
- 若 $B_M = 128, B_N = 256$，则 $G^* = \sqrt{108 \times 2} \approx 14.7$，但在较小的 $M$（如 $M=1024 \Rightarrow M_{\text{blk}}=8$）下过大的 $G$ 会导致整列退化，因此官方 CUDA 配置折中将 `GROUP_SIZE_M` 统一设为 `8`（HIP 设为 `4` 或 `6`）。

### 2.3 交互式 L2 Swizzling 调度模拟器

调节下方滑块中的 $M$/$N$ 方向分块数以及 `GROUP_SIZE_M`，实时观察并发窗口内前序 CTA 在输出矩阵 $C$ 中的分布形态、去重加载的 $A+B$ 块数以及计算/访存复用比变化：

<div data-widget="triton-l2-swizzle"></div>

### 2.4 一维 `pid` 到二维 `(pid_m, pid_n)` 重映射与尾组边界处理

官方代码中通过 7 行纯整数算术实现分组重排与非整除尾组截断：

```text
假设 num_pid_m = 5, num_pid_n = 4, GROUP_SIZE_M = 3
  => num_pid_in_group = 3 * 4 = 12

Group 0 (group_id = 0, first_pid_m = 0, group_size_m = min(5 - 0, 3) = 3):
  pid_n:    0    1    2    3
  pid_m=0 [ 0] [ 3] [ 6] [ 9]   <-- 组内按列优先：pid_m = 0 + (local_pid % 3)
  pid_m=1 [ 1] [ 4] [ 7] [10]                      pid_n = local_pid // 3
  pid_m=2 [ 2] [ 5] [ 8] [11]

Group 1 (group_id = 1, first_pid_m = 3, group_size_m = min(5 - 3, 3) = 2):
  pid_n:    0    1    2    3
  pid_m=3 [12] [14] [16] [18]   <-- 尾组自动收缩为 2 行！
  pid_m=4 [13] [15] [17] [19]       若不取 min(..., GROUP_SIZE_M)，pid 14 会越界到 pid_m=5
```

关键细节在于第 267 行：`group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)`。因为一维总网格大小精确等于 `num_pid_m * num_pid_n`（不额外发射冗余空块），所以最后一个分组可能不足 `GROUP_SIZE_M` 行。用 `group_size_m` 代替常量 `GROUP_SIZE_M` 计算组内局部行号和列号，确保尾组依然在 2 行内紧密按列优先排布，完全无越界、无空洞。

---

## 3. 二维指针广播、取模填充与编译器对齐提示

### 3.1 步长广播（Stride Broadcast）的地址空间追踪

在 Triton 中，矩阵子块的内存访问被表达为**二维指针张量（Tensor of Pointers）**：

```python
offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M   # shape: [B_M]
offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N   # shape: [B_N]
offs_k  = tl.arange(0, BLOCK_SIZE_K)                                # shape: [B_K]

a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
#                  [B_M, 1]                      [1, B_K]       --> [B_M, B_K]

b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
#                  [B_K, 1]                     [1, B_N]        --> [B_K, B_N]
```

这一设计的精妙之处在于**布局无关性（Layout Agnosticism）**：
- 若 $A$ 为行优先（`stride_am = K, stride_ak = 1`），沿 `offs_k` 方向相邻指针步长为 1 个元素，满足 128-bit 向量化合并访存（Coalescing）；
- 若 $B$ 为行优先（FP16 默认，`stride_bk = N, stride_bn = 1`），沿 `offs_bn` 方向合并访存；
- 若 $B$ 为列优先（FP8 预转置 `b = b.T`，`stride_bk = 1, stride_bn = K`），沿 `offs_k` 方向合并访存——**内核代码一行不用改**，Triton 编译器会自动根据步长是否为编译期常量 `1`（由运行时特化 `divisibility` / `equal_to_1` 识别）生成对应轴向的向量加载指令！

### 3.2 为什么 `M`/`N` 用取模 `% M` 回绕，而 `K` 维必须用掩码 `mask`？

这是一个极易被初学者忽略的数学正确性区别：

| 维度 | 越界处理机制 | 原因分析 |
| :--- | :--- | :--- |
| **`M` 维与 `N` 维** | 加载时取模回绕 `% M`、`% N`；仅在最终 `tl.store` 时施加二维掩码 `c_mask` | 输出元素 $C_{i,j}$ 仅依赖 $A$ 的第 $i$ 行和 $B$ 的第 $j$ 列，行间、列间互不耦合。越界行（$i \ge M$）回绕读取 $A[i \bmod M, :]$ 只是借用了合法地址空间内的任意有限值，最终在 `tl.store` 时被 `offs_cm[:, None] < M` 丢弃，既避免了 `tl.load` 上的二维掩码比较开销，又保证不会触发非法访存（Illegal Memory Access）。 |
| **`K` 维** | `tl.load(..., mask=offs_k < K - k * BLOCK_SIZE_K, other=0.0)` | 沿 $K$ 维执行的是**求积累加** $\sum_{k=0}^{K-1} A_{i,k} B_{k,j}$。若越界位置不做清零掩码而回绕，会把多余项累加进有效输出 $C_{i,j}$，直接破坏数值正确性！因此必须在 `tl.load` 中显式置 `other=0.0`。 |

> **工程边界提醒**：取模回绕 `% M` / `% N` 隐含了一个前提——输入的 `A` 和 `B` 内部不包含 `NaN`/`Inf`（虽然越界行最终不被写回，但若 `M < BLOCK_SIZE_M` 仅读取合法行不会影响有效行）。此外，在 `tl.cdiv(K, BLOCK_SIZE_K)` 迭代中，把条件写成 `offs_k < K - k * BLOCK_SIZE_K` 而非 `k * BLOCK_SIZE_K + offs_k < K`，能减少一次向量加法并让编译器识别出循环不变量 `offs_k`。

### 3.3 编译器整数与对齐提示：`tl.assume`、`tl.multiple_of` 与 `tl.max_contiguous`

GPU 全局访存性能高度依赖能否发射 **128-bit（16 字节）向量化加载指令**（例如 `ld.global.v4.b32` 或 Ampere 异步拷贝 `cp.async.cg.shared.global.L2::128B`）。如果编译器无法在静态分析阶段（Triton MLIR 的 `AxisInfoAnalysis`）证明指针块的连续性与对齐性，就会退化为逐元素的 16-bit/8-bit 标量加载，导致带宽腰斩甚至暴跌 4 倍。

在 Triton GEMM 的演进历程中，有三类核心编译器提示原语协同工作：

1. **`tl.assume(...)`（本版官方内核第 275–282 行）**：
   ```python
   tl.assume(pid_m >= 0)
   tl.assume(pid_n >= 0)
   tl.assume(stride_am > 0)
   tl.assume(stride_ak > 0)
   tl.assume(stride_bn > 0)
   tl.assume(stride_bk > 0)
   tl.assume(stride_cm > 0)
   tl.assume(stride_cn > 0)
   ```
   - **作用**：Triton 的整型参数默认为有符号整数（`i32`/`i64`）。若未知 `pid_m >= 0` 或 `stride > 0`，LLVM 在优化 `% M`、地址偏移乘法和循环归纳变量强度削减（Strength Reduction）时必须保守保留负数符号扩展和有符号取余路径。注入 `tl.assume` 后，后端可直接将其降级为更轻量的无符号/非负算术与高效的指针增量寻址。
2. **`tl.multiple_of(x, v)` 与 `tl.max_contiguous(x, v)`（经典 Triton 向量化对齐提示）**：
   在许多生产级 GEMM 变体（以及早期官方教程与自定义非对齐内核）中，常会在构造指针前显式标注：
   ```python
   offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
   offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)
   ```
   - **`tl.multiple_of(x, v)`**：向 `AxisInfoAnalysis` 承诺 `x` 的起始值（即索引 0 处的元素）能被编译期常量 `v` 整除。结合运行时特化（Triton 默认对所有张量指针和整除 16 的标量参数生成 `divisibility_16` 特化版本），编译器由此证明基址满足 **16 字节对齐**，解锁 `cp.async.cg` 128-bit 异步拷贝。
   - **`tl.max_contiguous(x, v)`**：向 `AxisInfoAnalysis` 承诺张量 `x` 中连续 `v` 个元素在数值上严格公差为 1（即 `x[i+1] == x[i] + 1`）。为什么需要它？因为当经过 `% M` 取模后，静态分析器保守认为模运算可能在中途发生“回绕跳变”（例如从 $M-1$ 跳回 $0$），从而丧失连续性证明！
   - **前提警告**：只有当你确认或能保证 `M` 是 `BLOCK_SIZE_M` 的整数倍（或至少在向量宽 8/16 元素粒度内不会跨边界回绕）时，才能对取模后的 `offs_am` 施加 `tl.max_contiguous`；否则编译器若基于虚假的连续性假设发射越界向量加载，会导致读到错误数据！因此，最新官方教程在保留通用任意 `(M, N, K)` 正确性的同时，改用安全的 `tl.assume` 配合 Triton 后端自动的 16 字节对齐特化与现代 `AxisInfo` 传播来兼顾正确性与极致向量化。

---

## 4. Tensor Core 降级、K 维软件流水线与融合尾声（Epilogue）

### 4.1 多级异步软件流水线（Software Pipelining）

在 `matmul_kernel` 的主循环中，看似是串行的 `tl.load -> tl.dot -> ptr += ...`，但实际上 Triton 编译器会根据 `num_stages` 参数自动将其重构为**多级环形缓冲区（Ring Buffer）异步软件流水线**（在 Ampere/Ada 上通过 `cp.async` 实现，在 Hopper/Blackwell 上通过 TMA 实现）：

```text
Shared Memory 环形缓冲（以 num_stages = 3 为例：Slot 0, Slot 1, Slot 2）

时间步      异步访存引擎 (HBM -> SMEM, cp.async)     Tensor Core (SMEM -> RF -> mma.sync)
-----------------------------------------------------------------------------------------
Prologue 0  Load Tile k=0  --> SMEM[0]               (等待数据预取)
Prologue 1  Load Tile k=1  --> SMEM[1]               (流水线填充)
-----------------------------------------------------------------------------------------
Loop k=0    Load Tile k=2  --> SMEM[2]   ||  并发  || Wait(SMEM[0]); acc += dot(A[0], B[0])
Loop k=1    Load Tile k=3  --> SMEM[0]   ||  并发  || Wait(SMEM[1]); acc += dot(A[1], B[1])
Loop k=2    Load Tile k=4  --> SMEM[1]   ||  并发  || Wait(SMEM[2]); acc += dot(A[2], B[2])
  ...                    ...             ||  并发  ||                 ...
-----------------------------------------------------------------------------------------
Epilogue    (无 HBM 加载)                            排空 SMEM[last-1], SMEM[last]
            Fused leaky_relu(acc in FP32) -> acc.to(FP16) -> Masked tl.store to HBM
```

- **隐藏访存延迟的定量条件**：HBM 访存延迟约 $400\text{--}600$ 个时钟周期。增大 `num_stages` 可以同时在飞（In-flight）发起更多步的 `cp.async` 预取，把 HBM 延迟彻底掩盖在 Tensor Core 计算时间内；代价是 Shared Memory 占用随 `num_stages` 线性倍增。

### 4.2 `tl.dot` 的硬件指令降级、FP32 累加与 FP8 `TN` 布局

1. **硬件矩阵核心降级**：
   - **NVIDIA CUDA**：`tl.dot(a, b, accumulator)` 在 Ampere/Ada 上被编译为 Warp 级同步矩阵乘指令 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`（FP16 输入、FP32 累加）或 `m16n8k32`（FP8 输入）；在 Hopper 上对大 Tile 可进一步降级为 Warpgroup 异步指令 `wgmma.mma_async`。
   - **AMD ROCm/HIP**：降级为 CDNA 架构的矩阵融合乘加指令（MFMA），例如 `v_mfma_f32_16x16x16_f16`。HIP Autotune 配置中的 `matrix_instr_nonkdim: 16` 正是在指示编译器选用 $16 \times 16$（而非 $32 \times 32$）非 $K$ 维形状的 MFMA 指令，以优化寄存器压力和波前（Wavefront）吞吐。
2. **为什么必须用 FP32 累加（`dtype=tl.float32`）？**
   - FP16 仅有 10 位尾数（精度约 $10^{-3}$），FP8（`e5m2`）更是只有 2 位尾数！当 $K = 4096$ 时，如果直接在 FP16/FP8 中做 4096 次点积累加，极易发生大数吃小数（Swamping）和数值溢出。
   - 在 A100/H100/CDNA 上，FP16/FP8 输入配 **FP32 累加**的 Tensor Core 吞吐量与纯 FP16 累加完全相同（或仅在消费级卡上有折减），属于“免费的高精度”。
3. **为什么 FP8 测试中要显式执行 `b = b.T`（预转置）？**
   - 观察代码第 385–387 行与第 435–437 行：
     ```python
     a = a.to(torch.float8_e5m2)
     # pre-transpose b for efficiency.
     b = b.T
     b = b.to(torch.float8_e5m2)
     ```
   - NVIDIA Tensor Core 的 FP8 MMA 指令仅原生支持 **`TN` 布局**（即 $A$ 为行优先、$K$ 维连续；$B$ 为列优先、$K$ 维连续，PTX 记为 `.row.col`）。对于 FP16，硬件提供 `ldmatrix.trans` 指令在从 SMEM 加载到寄存器时顺便完成 16-bit 矩阵转置；但 **硬件没有 8-bit 粒度的 `ldmatrix.trans`**！如果 FP8 矩阵 $B$ 按行优先存储，内核不得不在寄存器/SMEM 中执行昂贵的软件字节重排（Byte Permute），性能大幅退化。预先使 $B$ 的 $K$ 维连续（`stride_bk == 1`），就能直接走最高效的硬件 `TN` 数据通路。
   - **注意**：官方示例针对方阵 $M=N=K$，因此对 `(K, N)` 张量直接 `b = b.T` 后维度仍为 `(K, N)` 且步长变为 `(1, K)`（PyTorch `.to()` 对非连续 2D 张量保留原始步长）。若扩展至**非方阵** $K \ne N$，绝不能直接 `b = b.T`（会改变形状导致断言失败），而应先构造 `(N, K)` 的连续张量转成 FP8 后再 `.T`（详见文末练习 3）。
4. **零额外显存开销的 Epilogue 融合（`leaky_relu`）**：
   - 在主循环结束后、`accumulator.to(tl.float16)` 之前，整块 `[BLOCK_SIZE_M, BLOCK_SIZE_N]` 累加结果仍然驻留在 SM 的**片上寄存器文件（Register File）**中，且保持完整 FP32 精度。
   - 此时调用 `@triton.jit def leaky_relu(x)` 执行 `tl.where(x >= 0, x, 0.01 * x)`，无需将中间结果写回 HBM 再起一个单独的逐元素 Kernel 读取，**彻底省去 $2MN$ 元素的 HBM 往返流量**，同时避免先截断为 FP16 再激活带来的二次量化误差。

---

## 5. Autotune 搜索空间与硬件资源预算（SMEM / 寄存器 / Occupancy）

### 5.1 CUDA FP16、CUDA FP8 与 HIP 配置空间对比

| 目标平台 / 精度 | `BLOCK_SIZE_M × N` 范围 | `BLOCK_SIZE_K` | `GROUP_SIZE_M` | `num_stages` | `num_warps` | 设计动机 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CUDA FP16**（前 8 组） | `128×256` 到 `32×64` | `32` 或 `64` | `8` | `3`–`5` | `2`–`8` | 大矩阵选大 Tile 吃满 Tensor Core；小矩阵选 `32×64` / `64×32` 提高网格并行度与 `num_stages=5` 隐藏延迟 |
| **CUDA FP8**（后 8 组） | `256×128` / `128×256` 到 `128×32` | `64` 或 `128` | `8` | `3`–`4` | `4`–`8` | FP8 单元素 1 Byte（FP16 的一半），同等 SMEM 容量下将 `BLOCK_SIZE_K` 翻倍至 `128`，使 K 循环次数减半并匹配 `m16n8k32` 指令 |
| **AMD HIP**（8 组） | `32×32` 到 `256×256` | `64` | `4` 或 `6` | `2` | `8` | 适配 AMD CDNA 64 KB LDS（Shared Memory）容量限制（因此 `num_stages=2`）与 Wave64 架构，附加 `matrix_instr_nonkdim=16` |

### 5.2 共享内存（SMEM）与寄存器堆（Register File）精确核算

为什么大 Tile 必须配 `num_warps = 8` 且 `num_stages = 3`，而中等 Tile 配 `num_warps = 4` 且 `num_stages = 4`？由两道硬性物理天花板共同决定：

1. **共享内存约束（Shared Memory Ceiling）**：
   每个 CTA 的多级流水线缓冲占用约为：

$$\text{SMEM}_{\text{CTA}} \approx \text{num\_stages} \times (B_M B_K + B_K B_N) \times b_{\text{in}}$$

   - 检验第一组 FP16 配置（`128×256×64`, `num_stages=3`, $b_{\text{in}}=2$）：
     $$\text{SMEM} = 3 \times (128 \times 64 + 64 \times 256) \times 2\text{ B} = 3 \times 49{,}152\text{ B} = \mathbf{144\text{ KB}}$$
     正好落入 NVIDIA A100 单 SM **164 KB** 的共享内存上限之内（Occupancy = 1 CTA/SM）！如果贸然把 `num_stages` 加到 4，就需要 $192\text{ KB} > 164\text{ KB}$，直接编译/启动失败。
   - 检验 FP8 对应配置（`128×256×128`, `num_stages=3`, $b_{\text{in}}=1$）：
     $$\text{SMEM} = 3 \times (128 \times 128 + 128 \times 256) \times 1\text{ B} = 3 \times 49{,}152\text{ B} = \mathbf{144\text{ KB}}$$
     在完全相同的 144 KB 预算下，`BLOCK_SIZE_K` 完美翻倍至 128！

2. **寄存器堆约束（Register File Ceiling & Spill 风险）**：
   每个 SM 共有 $65{,}536$ 个 32-bit 寄存器，且**单线程上限为 255 个 32-bit 寄存器**。仅 FP32 `accumulator` 一项就需要 $B_M \times B_N$ 个 32-bit 寄存器，均摊到 `num_warps × 32` 个线程上：

$$R_{\text{acc/thread}} = \frac{B_M \times B_N}{32 \times \text{num\_warps}}$$

   - 对 `128×256`、`num_warps = 8`（256 线程）：$R_{\text{acc/thread}} = \frac{32{,}768}{256} = \mathbf{128}$ 寄存器/线程。留出 127 个寄存器用于存放 $A/B$ MMA 片段、指针和循环控制变量，刚好无溢出（Zero Register Spill）。
   - 若将 `128×256` 错误地配给 `num_warps = 4`（128 线程）：仅累加器就需要 $32{,}768 / 128 = \mathbf{256} > 255$ 寄存器/线程，必然触发毁灭性的 **Register Spill（寄存器溢出至 Local Memory/HBM）**，性能瞬间暴跌！
   - 对 `128×128`、`num_warps = 4`（128 线程）：$R_{\text{acc/thread}} = 16{,}384 / 128 = 128$ 寄存器/线程，恰到好处。

<div class="callout" markdown="1">
**性能曲线里的“锯齿现象（Wave Quantization）”解析**
观察下方 FP16 与 FP8 基准曲线，你会发现在 $M \in [1200, 4096]$ 区间内，无论是 cuBLAS 还是 Triton 都存在周期性的锯齿状性能起伏（例如 $M=2304$ 高于 $M=2432$）。这并非测量噪声，而是典型的**波次量化效应（Wave Quantization）**：假设单 SM 可驻留 1 个 CTA，A100 共有 108 个 SM。当输出总块数 $N_{\text{CTA}} = \lceil M/B_M \rceil \times \lceil N/B_N \rceil$ 恰好是 108 的整数倍（如 216 块 = 2 满波）时，所有 SM 满载；而当矩阵稍大一点导致 $N_{\text{CTA}} = 220$ 块时，最后多出的 4 个块不得不开启第 3 个波次，此时 104 个 SM 处于空转等待状态，直接拉低整体有效 TFLOPS！这一痛点将在 **Tutorial 09（Persistent Matmul）** 中通过持久化网格与动态任务切分加以解决。
</div>

### 5.3 官方基准测试表现解读

![FP16 方阵矩阵乘法性能基准（matmul-performance-fp16）：绿色曲线为 cuBLAS，蓝色曲线为 Triton，展示 M=N=K∈[256, 4096] 区间的 TFLOPS 对比与 Wave Quantization 锯齿特征](/assets/images/sphx_glr_03-matrix-multiplication_001.png)

![FP8（float8_e5m2）方阵矩阵乘法性能基准（matmul-performance-fp8）：绿色曲线为 Triton FP8 内核在 M=N=K∈[256, 4096] 区间的 TFLOPS 吞吐表现](/assets/images/sphx_glr_03-matrix-multiplication_002.png)

另需注意基准测试代码第 444 行中的一个经典细节：

```python
perf = lambda ms: 2 * M * N * K * 1e-12 / (ms * 1e-3)
return perf(ms), perf(max_ms), perf(min_ms)
```

由于吞吐量（TFLOPS）与耗时（`ms`）成**反比**，耗时越长（`max_ms`，80% 分位）对应的吞吐量越低，耗时越短（`min_ms`，20% 分位）对应的吞吐量越高，因此 `perf_report` 返回的三元组 `(median, min_perf, max_perf)` 必须写成 `(perf(ms), perf(max_ms), perf(min_ms))`，将 `max_ms` 与 `min_ms` 对调位置。

---

## 6. 深度推导与工程实战自测

{% details 思考题 1：非正方形分块（128×256）在 A100 上的最优 GROUP_SIZE_M 推导与边界验证 %}
**题目**：在 NVIDIA A100（108 个 SM，假设单波次并发执行 $W = 108$ 个 CTA）上运行 FP16 GEMM，选用配置 `BLOCK_SIZE_M = 128, BLOCK_SIZE_N = 256`，矩阵尺寸 $M = 4096, N = 4096, K = 4096$。
1. 请计算单波次（$W = 108$ 个 CTA）在理论最优值 $G^*$、默认配置 $G = 8$ 以及朴素行优先 $G = 1$ 下，各自需要从 HBM 加载到 L2 的去重总字节数 $V(G)$；
2. 若矩阵尺寸改为 $M = 1280, N = 4096$（即 `num_pid_m = 10, num_pid_n = 16`）且 `GROUP_SIZE_M = 8`，请手动追踪 `pid = 129` 对应的 `(group_id, first_pid_m, group_size_m, pid_m, pid_n)`。

**解答**：

**第 1 问**：首先计算网格总块数：$M_{\text{blk}} = 4096/128 = 32$，$N_{\text{blk}} = 4096/256 = 16$。
- **最优分组大小**（忽略 $N_{\text{blk}}=16$ 上限约束时）：
  $$G^* = \sqrt{W \cdot \frac{B_N}{B_M}} = \sqrt{108 \times \frac{256}{128}} = \sqrt{216} \approx 14.70$$
  取邻近整数 $G = 15$（此时覆盖列数 $\lceil 108 / 15 \rceil = 8 \le 16$，合法）：
  $$V(15) = 2 \times 4096 \times (15 \times 128 + 8 \times 256) = 8192 \times (1920 + 2048) = \mathbf{32.51\text{ MB}}$$
  （正好可以完全装进 A100 的 40 MB L2 Cache！）
- **官方默认配置 $G = 8$**：覆盖 $8$ 个块行、$\lceil 108 / 8 \rceil = 14 \le 16$ 个块列：
  $$V(8) = 8192 \times (8 \times 128 + 14 \times 256) = 8192 \times (1024 + 3584) = \mathbf{37.75\text{ MB}}$$
  同样小于 A100 的 40 MB L2 容量，且在更小 $M$ 上不易退化。
- **朴素行优先 $G = 1$**：前 108 个 CTA 将铺满 $\lceil 108 / 16 \rceil = 7$ 个块行，并且横跨**全部 16 个块列**！
  $$V(1) = 8192 \times (7 \times 128 + 16 \times 256) = 8192 \times (896 + 4096) = \mathbf{40.89\text{ MB}}$$
  注意在 $N_{\text{blk}}$ 更大的宽矩阵（如 $N = 16384 \Rightarrow N_{\text{blk}} = 64$）上，行优先差距会急剧扩大：$V(1) = 8192 \times (2 \times 128 + 64 \times 256) = 136.3\text{ MB}$（完全击穿 40 MB L2！），而 $V(8)$ 依然只需 **37.75 MB**，流量减少超过 **72%**！

**第 2 问**：已知 `num_pid_m = 10`, `num_pid_n = 16`, `GROUP_SIZE_M = 8`, `pid = 129`：
- `num_pid_in_group = 8 * 16 = 128`
- `group_id = 129 // 128 = 1`（进入尾组）
- `first_pid_m = 1 * 8 = 8`
- `group_size_m = min(10 - 8, 8) = 2`（尾组仅剩 2 行）
- `local_pid = 129 % 128 = 1`
- `pid_m = 8 + (1 % 2) = 9`
- `pid_n = 1 // 2 = 0`

验证结果：`pid = 128` 计算 `(8, 0)`，`pid = 129` 计算 `(9, 0)`，`pid = 130` 计算 `(8, 1)`，尾组按 2 行高紧密列优先扫描，无越界。
{% enddetails %}

{% details 思考题 2：诊断一个同时触发 SMEM 超限与 Register Spill 的非法 Autotune 配置 %}
**题目**：某工程师在 NVIDIA A100（每 SM 最大共享内存 $164\text{ KB}$，每 SM 寄存器总数 $65{,}536 \times 32\text{ bit}$，单线程最大寄存器 $255$）上为 FP16 `matmul_kernel` 添加了如下候选配置：
```python
triton.Config(
    {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8},
    num_stages=4, num_warps=4
)
```
请定量计算该配置在 **共享内存** 与 **寄存器堆** 两个维度上的硬件开销，指出哪两项约束被违反，并给出两种可行的修复方案及其对应的理论 Occupancy（每 SM 常驻 CTA 数）。

**解答**：

1. **共享内存开销核算**：
   $$\text{SMEM}_{\text{CTA}} = 4 \times (128 \times 64 + 64 \times 256) \times 2\text{ B} = 4 \times 49{,}152\text{ B} = \mathbf{192\text{ KB}} > 164\text{ KB}$$
   **结论 1**：违反单 SM 共享内存硬件上限，内核无法在该配置下正常发射（或在编译/运行期报错 `OutOfResources: shared memory`）。

2. **寄存器堆开销核算**：
   - 总线程数：$4 \times 32 = 128$ 线程/CTA。
   - 仅 FP32 `accumulator` 所需寄存器：$128 \times 256 = 32{,}768$ 个 32-bit 寄存器。
   - 均摊到每线程：$32{,}768 / 128 = \mathbf{256\text{ regs/thread}} > 255$！
   - 加上 $A/B$ MMA 操作数片段与地址指针（通常另需 $40\text{--}64$ 个寄存器），总需求高达 $300+\text{ regs/thread}$。
   **结论 2**：严重违反每线程 255 寄存器上限，编译期将被迫把数十个累加器寄存器溢出（Spill）到本地内存（Local Memory），导致每个 $K$ 步都伴随额外显存读写，算力断崖式暴跌。

3. **两种可行修复方案**：
   - **方案 A（保持大 Tile，扩大并行 Warp 并缩减流水级数）**：改为 `num_stages=3, num_warps=8`（即官方第 1 组配置）。
     - $\text{SMEM} = 144\text{ KB} \le 164\text{ KB}$；
     - $R_{\text{acc/thread}} = 32{,}768 / 256 = 128 \le 255$（总占用约 $256 \times 200 \approx 51{,}200 \le 65{,}536$）；
     - 理论 Occupancy：$\min(\lfloor 164/144 \rfloor, \lfloor 65536/51200 \rfloor) = \mathbf{1\text{ CTA/SM}}$。
   - **方案 B（保持 `num_stages=4, num_warps=4`，将输出 Tile 减半）**：改为 `BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32`（即官方第 3 组配置）。
     - $\text{SMEM} = 4 \times (128\times 32 + 32\times 128) \times 2 = \mathbf{64\text{ KB}} \le 164\text{ KB}$；
     - $R_{\text{acc/thread}} = 16{,}384 / 128 = 128$（总占用约 $128 \times 200 = 25{,}600$）；
     - 理论 Occupancy：$\min(\lfloor 164/64 \rfloor, \lfloor 65536/25600 \rfloor) = \mathbf{2\text{ CTAs/SM}}$，可在中等尺寸矩阵上获得更好的延迟掩盖。
{% enddetails %}

{% details 思考题 3：工程陷阱排查——将 FP8 预转置扩展至非方阵，并融合 Bias + GELU Epilogue %}
**题目**：
1. 在官方单元测试与基准脚本中，FP8 输入使用 `b = b.T; b = b.to(torch.float8_e5m2)`。如果将测试矩阵改为非方阵 $A \in \mathbb{R}^{512 \times 1024}$、$B \in \mathbb{R}^{1024 \times 256}$，直接复用这三行代码会发生什么错误？应如何正确构造符合硬件 `TN` 布局的非方阵 FP8 矩阵 $B$？
2. 请写出在 `matmul_kernel` 中将偏置向量 `bias`（形状 `[N]`）与近似 GELU 激活函数同时融合在 FP32 Epilogue 中的关键 Triton 代码，并说明 `bias` 加载时应如何处理 `N` 维边界。

**解答**：

**第 1 问（非方阵 FP8 预转置陷阱）**：
- 若先按 `(K, N) = (1024, 256)` 创建 `b` 再执行 `b = b.T`，则 `b.shape` 变为 `(256, 1024)`，调用 `matmul(a, b)` 时立即触发 `assert a.shape[1] == b.shape[0]`（`1024 != 256`）报错！
- 正确做法是按转置后的逻辑形状 `(N, K)` 创建连续权重（这也与 PyTorch `nn.Linear.weight` 的 `(out_features, in_features)` 存储方式完全一致），先量化为 FP8，最后取转置视图 `.T`：
```python
# 正确构造满足 TN 布局（stride_bk == 1, stride_bn == K）的非方阵 FP8 B
b_nk = torch.randn((N, K), device=DEVICE, dtype=torch.float16).to(torch.float8_e5m2)
b = b_nk.T  # shape = (K, N), stride = (1, K) -> K 维连续！
```
此时 `b.shape == (K, N)`，且 `b.stride(0) == 1`、`b.stride(1) == K`，`matmul_kernel` 内核无需做任何改动即可触发原生 FP8 `TN` Tensor Core 路径。

**第 2 问（FP32 融合 `Bias + GELU` Epilogue 实现）**：
只需向 `matmul_kernel` 额外传入 `bias_ptr` 参数，并在 K 维循环结束、转换为 FP16 之前执行：
```python
    # K 循环结束后，accumulator 形状为 [BLOCK_SIZE_M, BLOCK_SIZE_N], dtype=tl.float32
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # 1. 加载 1D bias 并通过广播 [1, BLOCK_SIZE_N] 累加到 FP32 累加器中
    #    必须使用 offs_cn < N 掩码防止越界访存，且转为 float32 保持精度
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_cn, mask=offs_cn < N, other=0.0).to(tl.float32)
        accumulator += bias[None, :]

    # 2. 在 FP32 寄存器中原地融合精确 GELU（利用 tl.math.erf）
    if ACTIVATION == "gelu":
        accumulator = 0.5 * accumulator * (1.0 + tl.math.erf(accumulator * 0.7071067811865476))

    # 3. 最后再截断为 FP16 并带二维掩码写回 HBM
    c = accumulator.to(tl.float16)
```
因为 `bias` 仅需加载长度为 `BLOCK_SIZE_N` 的一维向量（约 512 字节），且全都在 L2 中被同列的所有 CTA 复用，整个 `Bias + GELU` 融合几乎零额外显存耗时，相比拆分为 `matmul + add + gelu` 三个独立 PyTorch Kernel 可省去整整 2 次全尺寸 $[M, N]$ 张量的 HBM 读写往返。
{% enddetails %}
