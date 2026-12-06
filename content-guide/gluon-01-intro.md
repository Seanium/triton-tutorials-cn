在 Triton 的抽象世界里，开发者只需描述分块（Tile）级别的数学运算，编译器便会自动推导张量布局、分配共享内存（SMEM）并编排软件流水线。这套“声明式自动编译”在 80% 的算子上表现优异，但在 Hopper/Blackwell 架构下冲击硬件峰值（例如 8 TB/s 显存带宽或数千 TFLOPS 的异步张量核吞吐）时，编译器黑盒一旦做出次优决策，开发者几乎没有抓手。**Gluon** 正是为打破这层黑盒而生——它与 Triton 共享同一套 Python 前端与 MLIR 编译器基础设施，却将 **TTGIR（TritonGPU IR）级**的显式硬件控制权交还给工程师。

---

## 本课在 GPU 系统栈中的位置与学习地图

现代高性能算子开发长期面临“两极分化”的工程张力：一端是 **Triton**，开发效率极高，但布局选择、SMEM Swizzle、异步拷贝与 Warp Specialization 全部隐藏在编译器 Pass 中；另一端是 **CUDA C++ / CUTLASS / CuTe**，能够精细操控每一条 PTX 指令与寄存器分配，但模版元编程复杂度极高，开发迭代周期长。

**Gluon 精准卡位在 Triton 与 CUTLASS 之间的“黄金甜点层”**：它保持 Python DSL 与 Tile 级 SPMD 的简洁表达，同时把 TTGIR 的核心硬件原语（Layout、SMEM/TMEM、异步指令、Barrier 与 Warp 角色分工）全部显式化。本教程（G01）建立 Gluon 的执行模型与性能直觉，后续五课将沿硬件特性逐级攀登：

- **G01（本课）**：`@gluon.jit` 执行模型、Triton vs. Gluon 编译边界、标量拷贝的带宽瓶颈诊断、引出 `gl.BlockedLayout`。
- **G02（Layouts）**：`BlockedLayout` / `SliceLayout` / `SharedLayout` / `LinearLayout` 的代数映射与 Swizzle 消除 Bank Conflict。
- **G03（`cp.async`）**：绕过寄存器直写 SMEM 与多级软件流水线（Software Pipelining）。
- **G04（TMA & `mbarrier`）**：Hopper/Blackwell 硬件张量内存加速器与异步字节计数屏障。
- **G05–G06（WGMMA / `tcgen05` & Persistent GEMM）**：4-Warp 异步矩阵乘、Blackwell 256 KB 专用 TMEM 累加器与 Warp Specialization。

---

## 编译器栈解剖：Triton 与 Gluon 的分叉点

尽管 Gluon 复用 Triton 的 Python AST 解析器、`@triton.autotune`、运行时启动器与 LLVM/PTX 代码生成后端，但二者在 **MLIR 中端优化管线**上存在决定性分叉：

```text
                       Python DSL 源码 (.py)
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
          @triton.jit                       @gluon.jit
      (高层声明式 Tile 语义)             (底层显式硬件 Tile 语义)
                 │                               │
                 ▼                               │
      TTIR (Triton IR)                           │  直接构造带显式 Layout
      • 无硬件布局属性                            │  与显式异步原语的 IR
      • 隐式 SMEM / 流水线                       │
                 │                               │
                 ▼                               │
   ┌──────────────────────────┐                  │
   │ 编译器自动推理 Pass (黑盒) │                  │
   │ • Coalesce / Layout 推导  │                  │
   │ • 自动插入 SMEM 与拷贝     │                  │
   │ • 自动 Software Pipeline  │                  │
   │ • 自动 Warp Specialization│                  │
   └─────────────┬────────────┘                  │
                 │                               │
                 ▼                               ▼
      ═══════════════════════════════════════════════════════
                  TTGIR (TritonGPU Dialect IR)
        • 每个 Tensor 带精确 #ttg.blocked / #ttg.nvmma_shared
        • 显式 SMEM / TMEM 生命周期与 TMA / WGMMA / tcgen05 指令
      ═══════════════════════════════════════════════════════
                                 │
                                 ▼
                LLVM IR  ──▶  PTX / AMDGCN  ──▶  SASS
```

在 Triton 路径中，开发者编写的是硬件无关的 **TTIR**，最终生成的 **TTGIR** 质量高度依赖编译器启发式 Pass 是否命中当前算子模式；而在 Gluon 路径中，开发者直接在 Python 里描述 **TTGIR 级别的对象与变换**——布局不再是编译器猜测的结果，而是类型系统的一部分。

### 核心系统对比：Triton vs. Gluon vs. CUDA/CUTLASS

| 系统维度 | Triton（高层声明式） | Gluon（TTGIR 级显式方言） | CUDA C++ / CUTLASS |
| :--- | :--- | :--- | :--- |
| **核心抽象层** | TTIR（硬件无关 Tile） | **TTGIR（硬件显式 Tile）** | 线程级 SIMT / CuTe Layout |
| **张量布局（Layout）** | 编译器 Pass 自动推导与插入转换 | **显式声明**（`gl.BlockedLayout`、`NVMMASharedLayout` 等） | 手写 CuTe `Layout` / 线程索引映射 |
| **SMEM / TMEM 管理** | 编译器隐式分配与回收 | **显式分配与释放**（`allocate_shared_memory` / TMEM 描述符） | `__shared__` / `tcgen05.alloc` 手工管理 |
| **异步数据搬运** | `num_stages` 提示编译器自动流水化 | **显式调用** `cp.async`、TMA 描述符、`mbarrier` 同步 | 手写 PTX 内联汇编或 CUTLASS 封装 |
| **张量核指令（MMA）** | 统一 `tl.dot`，由后端自动选择指令 | **显式控制** `mma_v2`、Hopper WGMMA、Blackwell `tcgen05` | 手写 `mma.sync` / `wgmma.mma_async` / `tcgen05` |
| **Warp Specialization** | 仅靠编译器启发式或实验选项 | **显式划分** Producer / Consumer Warp 与寄存器配额（`setmaxnreg`） | 手写 Warp 分支与 `setmaxnreg` 同步 |
| **宿主机接口与调优** | `kernel[grid](...)` + `@triton.autotune` | **完全复用** Triton 启动器与 `@triton.autotune` | C++ Host API / 手动模板实例化分发 |
| **适用工程场景** | 快速原型、80%+ 常规融合算子 | 冲击硬件极限的 GEMM / Attention / 定制通信核 | 极限底层库（cuBLAS / cuDNN / FlashAttention） |

---

## 交互式硬件演进视图：三代 GPU 流水线与 Gluon 控制面

为了直观理解 Gluon 暴露的底层硬件原语在 NVIDIA 三代数据中心架构上的演进差异，可以通过下方交互面板切换 **Ampere**、**Hopper** 与 **Blackwell**，并调整软件流水线级数（Stages），观察 DMA 引擎、MMA 发射粒度、累加器存储位置以及寄存器分配策略的本质变化：

<div data-widget="triton-gluon-pipeline"></div>

从交互面板可以清晰看到一个系统级趋势：**硬件异步度越高，编译器自动推理就越难同时顾及最优数据流、零 Bank Conflict 的 Swizzle 与跨 SM 协作**。到了 Hopper 的 `TMA + WGMMA + setmaxnreg` 乃至 Blackwell 的 `2-CTA Multicast + tcgen05.mma + 256 KB 专用 TMEM`，将控制权以结构化 Python DSL 暴露给工程师（即 Gluon），便成为兼顾研发速度与极限性能的必然选择。

---

## 实测诊断：为何 `01-intro.py` 的 `memcpy` 仅跑出 `666.24 GB/s`？

在 `01-intro.py` 的基准测试中，输入张量包含 $N = 2 \ll 30 = 2^{31}$ 个 `float32` 元素（单张量 $8\text{ GiB}$），一次 `memcpy` 的总显存读写流量为：

$$V_{\text{total}} = 2 \times 2^{31} \times 4\text{ B} = 16\text{ GiB}$$

在 **NVIDIA GB200**（HBM3e 峰值带宽 $8\text{ TB/s} = 8000\text{ GB/s}$）上，即使经过 `@triton.autotune` 选出最优 `XBLOCK = 2048`，实测耗时仍高达 $24.00\text{ ms}$，有效带宽仅：

$$\text{BW}_{\text{eff}} = \frac{16\text{ GiB}}{24.00 \times 10^{-3}\text{ s}} \approx 666.24\text{ GB/s} \approx 8.3\%\;\text{Peak}$$

导致其余 $91.7\%$ 带宽白白流失的根本原因，是设备端代码中的标量循环：

```python
for i in range(start, end):
    value = gl.load(in_ptr + i)
    gl.store(out_ptr + i, value)
```

从 GPU 微架构视角拆解，这段标量循环同时触发了三重硬伤：

1. **Warp 内零空间并行度与访存合并失效（Uncoalesced Scalar Access）**：
   每个 Gluon Program 映射为一个 CTA；这里启动配置为 `num_warps=1`（32 个线程）。然而循环变量 `i` 是一个**跨线程一致的标量（Uniform Scalar）**——全 Warp 32 个线程在同一拍访问的是同一个 4 字节地址 `in_ptr + i`！硬件无法将 32 个线程的请求合并为 128 字节（Cache Line）甚至 512 字节（`32 lanes × LDG.E.128`）的宽突发事务，单次请求的有效载荷与最低 32 字节 L2/HBM Sector 事务之比仅为 $4 / 32 = 12.5\%$（即便硬件将其合并为单次标量读取并广播，每条指令搬运的有效数据量也仅为满宽向量指令的 $4 / 512 = 0.78\%$）。
2. **指令级串行依赖与内存级并行度（MLP）枯竭**：
   根据 **Little's Law（利特尔法则）**，要想打满 GB200 的 $8\text{ TB/s}$ 显存带宽，假设 HBM 访存往返延迟 $L \approx 400\text{ ns}$，全芯片必须同时维持的在途访存数据量（In-Flight Bytes）至少为：
   $$B_{\text{in-flight}} = \text{BW}_{\text{peak}} \times L = 8000\text{ GB/s} \times 400 \times 10^{-9}\text{ s} = 3.2\text{ MB}$$
   在标量循环中，`gl.store(out_ptr + i, value)` 紧跟在 `gl.load(in_ptr + i)` 之后形成真数据依赖（RAW），每个驻留 CTA 在任一时刻最多只有区区 $4\text{ B}$ 的在途请求。即便全卡数百个 SM 塞满 CTA，总在途字节数也远低于 $3.2\text{ MB}$ 的饱和阈值（实际之所以能勉强达到 $666\text{ GB/s}$，很大程度上靠的是 L2 Cache Line 预取命中了同一 Cache Line 内的后续标量元素）。
3. **发射带宽（Issue Throughput）浪费**：
   拷贝 $2^{31}$ 个元素需要执行 $2^{31}$ 次标量 Load 与 $2^{31}$ 次标量 Store，加上循环计数器递增与分支跳转，大量 Warp 调度周期被消耗在标量控制指令上，而不是宽位宽的 `LDG.E.128` / `STG.E.128` 向量访存指令上。

<div class="callout" markdown="1">
**工程核心诊断：为什么 Gluon 拒绝替你“偷偷向量化”？**

在 Triton 中，当你写 `offsets = start + tl.arange(0, XBLOCK)` 并调用 `tl.load(in_ptr + offsets)` 时，编译器会自动决定每个线程负责哪几个元素、是否按 128-bit 向量化、用几个 Warp 均分。但在 Gluon 中，一旦从标量 `gl.load(in_ptr + i)` 迈向分块（Tile）级别的 `gl.arange` + `gl.load`/`gl.store`，你**必须显式传入一个 Layout** 来精确回答硬件的终极问题：**这个 Tile 里的每一个元素，究竟驻留在哪个 Warp、哪条 Lane 的哪一个寄存器中？**
</div>

---

## 深度解剖 `gl.BlockedLayout`：从硬件层级到坐标映射数学

`gl.BlockedLayout` 是 Gluon 中最基础、使用频率最高的分布式寄存器布局（同时也是实现全局显存合并访存与 Blackwell TMEM 寄存器交互的基石）。它用四个核心参数完整刻画了“**寄存器 $\to$ 线程（Lane）$\to$ Warp $\to$ CTA**”的四级 GPU 硬件层级：

```python
layout = gl.BlockedLayout(
    size_per_thread=[...],   # 每个线程在单个基础块内持有的连续子块形状
    threads_per_warp=[...],  # 单个 Warp 内 32 个线程的排布形状
    warps_per_cta=[...],     # 单个 CTA 内所有 Warp 的排布形状
    order=[...],             # 从最内层（最快变化）到最外层（最慢变化）的维度排列顺序
)
```

### 1. 合法性约束与基础块形状公式

设张量秩（Rank）为 $R$（例如 1D 向量 $R=1$，2D 矩阵分块 $R=2$），每个参数都是长度为 $R$ 且各分量均为 $2$ 的幂次的整数列表，必须满足以下硬件约束：

1. **Warp 线程数约束**（NVIDIA GPU 为 32，AMD CDNA 为 64）：
   $$\prod_{d=0}^{R-1} \text{threads\_per\_warp}[d] = \text{WARP\_SIZE} \quad (\text{NVIDIA} = 32)$$
2. **CTA Warp 数约束**（必须与启动参数 `num_warps` 一致）：
   $$\prod_{d=0}^{R-1} \text{warps\_per\_cta}[d] = \text{num\_warps}$$
3. **单个基础块覆盖的逻辑形状（Block Shape）**：
   $$\text{BlockShape}[d] = \text{size\_per\_thread}[d] \times \text{threads\_per\_warp}[d] \times \text{warps\_per\_cta}[d], \quad \forall d \in \{0, \dots, R-1\}$$

### 2. 当张量形状 $\neq$ BlockShape 时：平铺（Tiling）与广播（Broadcasting）

一个 `BlockedLayout` 描述的是单个“基础块（Block）”的映射；当它被绑定到某个形状为 $\text{TensorShape}$ 的实际张量上时，每个维度 $d$ 遵循严格的确定性规则：

- **情形 A（$\text{TensorShape}[d] \ge \text{BlockShape}[d]$，增加寄存器平铺）**：
  沿维度 $d$ 复制 $K_d = \text{TensorShape}[d] / \text{BlockShape}[d]$ 个基础块（Block Tiles），按 `order` 指定的顺序为每个线程追加更多寄存器。此时，单个线程持有的总元素数（对 FP32 即寄存器数）为：
  $$N_{\text{elem/thread}} = \left(\prod_{d=0}^{R-1} \text{size\_per\_thread}[d]\right) \times \left(\prod_{d=0}^{R-1} \max\!\left(1, \frac{\text{TensorShape}[d]}{\text{BlockShape}[d]}\right)\right)$$
- **情形 B（$\text{TensorShape}[d] < \text{BlockShape}[d]$，层级广播冗余存储）**：
  基础块本身的硬件划分不变，逻辑张量沿维度 $d$ **按“Warp $\to$ Thread（Lane）$\to$ Register”由外向内的优先级进行广播复制**。这意味着即便逻辑元素很少，CTA 消耗的物理寄存器总数仍不低于 $\prod_d \text{BlockShape}[d]$，多个 Warp/Lane 将持有相同数据的副本。

---

### 3. 具体映射实例 A：将 `01-intro.py` 的 1D `memcpy` 改造为满宽合并访存

假设我们将 `memcpy` 的分块长度设为 `XBLOCK = 2048`（FP32，4 字节/元素），启动 `num_warps = 4`（128 线程/CTA），并构造如下 1D `BlockedLayout`：

```python
layout = gl.BlockedLayout(
    size_per_thread=[4],     # 每线程每次连续持有 4 个 FP32 = 16 B -> 触发 LDG.E.128！
    threads_per_warp=[32],   # 1 个 Warp 32 条 Lane 沿第 0 维连续展开
    warps_per_cta=[4],       # 4 个 Warp 沿第 0 维连续展开
    order=[0],
)
# 在 Gluon 内核中构造分布式偏移并执行分块读写（将于 G02 展开实战）：
# offsets = pid * XBLOCK + gl.arange(0, XBLOCK, layout=layout)
# mask = offsets < xnumel
# val = gl.load(in_ptr + offsets, mask=mask)
# gl.store(out_ptr + offsets, val, mask=mask)
```

逐层核算其硬件映射与访存事务：

- **单基础块覆盖元素数**：$\text{BlockShape} = [4 \times 32 \times 4] = [512]$。
- **单 Warp 覆盖跨度**：$4 \times 32 = 128$ 个 FP32 元素 $= 512\text{ B}$ 连续显存。
- **向量化与合并效果**：同一条 `LDG.E.128` 指令下，Warp 内的 32 条 Lane（`T0` 到 `T31`）各自加载紧邻的 16 字节，合起来恰好精准覆盖 **4 条完整的 128 字节 L1 Cache Line（16 个 32 字节 HBM Sector）**，总线利用率从 $12.5\%$ 直接跃升至 **$100\%$**！
- **平铺次数与寄存器占用**：$2048 / 512 = 4$ 个基础块，每线程仅占用 $4 \times 4 = 16$ 个 32-bit 寄存器，并且这 4 次 128-bit Load 之间完全没有数据依赖，编译器可将其批量前置发射，极大地拉升在途字节数（MLP）。

单个基础块（元素 `0..511`）到 `(Warp, Lane, Reg)` 的精确映射如下：

```text
Block 0 (元素索引 0 .. 511):
┌────────────────────────────── Warp 0 (0 .. 127) ──────────────────────────────┐
│ T0: [  0,  1,  2,  3] │ T1: [  4,  5,  6,  7] │ ... │ T31: [124,125,126,127]  │
│      (16B LDG.E.128)  │      (16B LDG.E.128)  │     │       (16B LDG.E.128)   │
└───────────────────────────────────────────────────────────────────────────────┘
┌────────────────────────────── Warp 1 (128 .. 255) ────────────────────────────┐
│ T0: [128,129,130,131] │ T1: [132,133,134,135] │ ... │ T31: [252,253,254,255]  │
└───────────────────────────────────────────────────────────────────────────────┘
  ... Warp 2 (256 .. 383), Warp 3 (384 .. 511) ...

Block 1 (元素索引 512 .. 1023) -> 复用同一批 128 个线程，存入各线程的 Reg 4..7
Block 2 (元素索引 1024 .. 1535) -> 存入各线程的 Reg 8..11
Block 3 (元素索引 1536 .. 2047) -> 存入各线程的 Reg 12..15
```

---

### 4. 具体映射实例 B：2D `BlockedLayout` 与 `order` 维度序的影响

再看一个经典的 2D 布局（同样也是 G02 的核心教学范例）：

```python
layout_2d = gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[16, 2],
    warps_per_cta=[2, 2],
    order=[1, 0],
)
```

1. **计算基础块形状**：
   $$\text{BlockShape} = [2 \times 16 \times 2,\;\; 4 \times 2 \times 2] = [64,\; 16]$$
   其中 `threads_per_warp` 乘积 $16 \times 2 = 32$，`warps_per_cta` 乘积 $2 \times 2 = 4$（要求 `num_warps=4`）。
2. **`order` 如何决定寄存器与线程编号方向**：
   `order=[1, 0]` 表示**第 1 维（列）是变化最快的维度（行主序 Row-Major）**，第 0 维（行）是外层维度。对比单个线程 `T` 持有的 `2 × 4` 子块：

```text
order = [1, 0]（行主序：列先增）          order = [0, 1]（列主序：行先增）
[[T:0, T:1, T:2, T:3],                   [[T:0, T:2, T:4, T:6],
 [T:4, T:5, T:6, T:7]]                    [T:1, T:3, T:5, T:7]]
```

   在 `order=[1, 0]` 下，单个线程的 `T:0..T:3` 占据同一行内 4 个相邻列元素（若为行主序存储的 FP32 矩阵，恰好对应连续 16 字节，可合并为单条 `LDG.E.128`）；而若错配为 `order=[0, 1]`，`T:0` 与 `T:1` 落在相邻两行，地址跨度为整行 Stride，向量化彻底失效。
3. **Warp 级完整展开（`threads_per_warp=[16, 2]`, `order=[1, 0]`）**：
   32 条 Lane 排布为 `16 行 × 2 列`（`[T0, T1]` 在最上方，`[T30, T31]` 在最下方），将每条 Lane 替换为其 `2 × 4` 寄存器子块后，单个 Warp 覆盖 `32 × 8` 元素区域：

```text
行 0: [ T0:0,  T0:1,  T0:2,  T0:3,   T1:0,  T1:1,  T1:2,  T1:3]
行 1: [ T0:4,  T0:5,  T0:6,  T0:7,   T1:4,  T1:5,  T1:6,  T1:7]
行 2: [ T2:0,  T2:1,  T2:2,  T2:3,   T3:0,  T3:1,  T3:2,  T3:3]
行 3: [ T2:4,  T2:5,  T2:6,  T2:7,   T3:4,  T3:5,  T3:6,  T3:7]
 ...
行30: [T30:0, T30:1, T30:2, T30:3,  T31:0, T31:1, T31:2, T31:3]
行31: [T30:4, T30:5, T30:6, T30:7,  T31:4, T31:5, T31:6, T31:7]
```

4. **大张量平铺 vs. 小张量广播的寄存器账本**：
   - 若将其用于 `128 × 128` FP32 张量：基础块网格为 `[128/64, 128/16] = [2, 8]`（共 16 个基础块），每线程占用 $8 \times 16 = 128$ 个 32-bit 寄存器——这已占据 NVIDIA 单线程 255 寄存器硬上限的一半，极易在叠加其他中间张量时诱发 **Register Spill（寄存器溢出至 Local Memory）**。
   - 若将其用于 `32 × 8` FP32 张量：比例为 `[64/32, 16/8] = [2, 2]`，恰好等于 `warps_per_cta=[2, 2]`，因此 4 个 Warp 各自保存一份完全相同的 `32 × 8` 副本（例如元素 `(0, 0)` 同时存在于 `T0:0 | T32:0 | T64:0 | T96:0`），物理消耗 $64 \times 16 = 1024$ 个寄存器而非 $256$ 个。

<div class="callout" markdown="1">
**工程铁律：宿主机“零惊讶”与设备端“零隐式开销”**

从 `01-intro.py` 可以看到，Gluon 在宿主机侧完全兼容 Triton 的 `kernel[grid](...)`、`@triton.autotune` 与 `triton.testing.do_bench`。这让工程师可以在不改动任何 PyTorch 集成胶水代码的前提下，把瓶颈算子逐个从 `@triton.jit` 迁移到 `@gluon.jit`；同时在设备端坚持“**所有 Layout、SMEM 分配与异步同步皆显式可见**”，杜绝编译器悄悄插入高代价 Layout 转换（经过 SMEM 中转）或静默触发寄存器溢出的隐患。
</div>

---

## 深度自测与计算推导题

完成以下两道硬件级计算题，检验你对 `gl.BlockedLayout` 地址映射、向量化访存与寄存器预算的精确掌控能力。

{% details 练习 1：1D FP16 向量拷贝的 BlockedLayout 设计与元素反查 %}
**题目**：你正在将 `01-intro.py` 中的 `memcpy` 改造为面向 **FP16（2 字节/元素）** 的高性能 Gluon 分块拷贝内核，设定每 CTA 处理 `XBLOCK = 4096` 个元素，启动参数 `num_warps = 4`（NVIDIA GPU，每 Warp 32 线程）。

1. 为了让每条线程通过单条 **128-bit 向量化指令（`LDG.E.128`）** 满宽访存，应如何设置 `gl.BlockedLayout` 的四个参数？
2. 在该布局下，单个基础块（Block）覆盖多少元素？每条线程总共占用多少个 32-bit GPU 物理寄存器？
3. 在单个 CTA 局部索引区间 `[0, 4096)` 内，元素 **`idx = 1357`** 属于第几个基础块重复（`block_rep`）、哪一个 `warp`、该 Warp 内的哪一条 `lane`，以及该线程本地的第几个 FP16 元素？
4. 单个 Warp 执行一次 `LDG.E.128` 指令会触发多少次 128 字节 L1 Cache Line 事务？

---

**参考解答**：

1. **布局参数设计**：
   - `LDG.E.128` 单次加载 $16\text{ B}$，对于 2 字节的 FP16，每线程需连续持有 $16 / 2 = 8$ 个元素，故 `size_per_thread=[8]`。
   - 配合 NVIDIA 硬件 Warp 宽度与 `num_warps=4`，完整配置为：
     ```python
     gl.BlockedLayout(
         size_per_thread=[8],
         threads_per_warp=[32],
         warps_per_cta=[4],
         order=[0],
     )
     ```
2. **基础块大小与寄存器预算**：
   - $\text{BlockShape} = [8 \times 32 \times 4] = [1024]$ 个 FP16 元素。
   - 由于 `XBLOCK = 4096`，每个 CTA 沿第 0 维平铺 $4096 / 1024 = 4$ 个基础块。
   - 每线程持有 $8 \times 4 = 32$ 个 FP16 元素；由于 GPU 每个 32-bit 寄存器可打包存储 2 个 FP16（`half2`），因此每线程仅占用 $32 / 2 = \mathbf{16}$ **个 32-bit 物理寄存器**。
3. **元素 `idx = 1357` 的精确归属反查**：
   - 基础块重复编号：`block_rep = 1357 // 1024 = 1`，块内偏移 `rem0 = 1357 % 1024 = 333`。
   - 单个 Warp 跨度为 $8 \times 32 = 256$ 元素：`warp = 333 // 256 = 1`，Warp 内偏移 `rem1 = 333 % 256 = 77`。
   - 每条 Lane 跨度为 `size_per_thread = 8`：`lane = 77 // 8 = 9`，子块内偏移 `elem_in_block = 77 % 8 = 5`。
   - **验算**：$1 \times 1024 + 1 \times 256 + 9 \times 8 + 5 = 1357$，完全吻合！
   - 该线程在 CTA 内的全局线程号为 `tid = 1 * 32 + 9 = 41`，该元素位于其本地 32 个 FP16 中的第 `1 * 8 + 5 = 13` 号位置（即第 `13 // 2 = 6` 号 32-bit 寄存器的高 16 位）。
4. **访存事务核算**：
   - 单个 Warp 的 32 条 Lane 各自读取紧邻的 16 字节，合计数 $32 \times 16\text{ B} = 512\text{ B}$ 严格连续对齐地址，恰好对应 $512 / 128 = \mathbf{4}$ **条完整的 128 字节 L1 Cache Line**（16 个 32 字节 Sector），达到 $100\%$ 合并访存效率。
{% enddetails %}

{% details 练习 2：2D BlockedLayout 坐标正向推演与小张量广播存储分析 %}
**题目**：考虑一个绑定到 `128 × 64` FP32 张量上的 2D Gluon 布局：

```python
layout = gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[8, 4],
    warps_per_cta=[4, 1],
    order=[1, 0],
)
```

1. 计算该布局的 `BlockShape`，并验证其是否满足 NVIDIA GPU 的 Warp 线程数约束及对应的 `num_warps` 要求。
2. 对于 `128 × 64` FP32 张量，共有多少个基础块平铺？每条线程占用多少个 32-bit 寄存器？
3. 在第 0 个基础块（Block Tile 0）内部，请精确推导出 **`(warp=2, lane=5, reg=3)`** 所持有的逻辑坐标 `(row, col)`。
4. 若将完全相同的 `layout` 绑定到一个更小的 `32 × 16` FP32 张量上，哪几个 Warp 会持有相同的数据副本？整个 CTA 实际消耗多少个 32-bit 物理寄存器？

---

**参考解答**：

1. **基础块形状与合法性校验**：
   - $\text{BlockShape} = [2 \times 8 \times 4,\;\; 4 \times 4 \times 1] = \mathbf{[64,\; 16]}$。
   - 校验：$\prod \text{threads\_per\_warp} = 8 \times 4 = 32$（符合 NVIDIA Warp 大小）；$\prod \text{warps\_per\_cta} = 4 \times 1 = 4$（内核启动须指定 `num_warps=4`）。
2. **平铺数量与寄存器占用**：
   - 平铺网格为 $[128/64,\; 64/16] = [2,\; 4]$，共 $2 \times 4 = \mathbf{8}$ **个基础块**。
   - 单个基础块内每线程持有 $2 \times 4 = 8$ 个 FP32 寄存器，因此整张 `128 × 64` 张量每线程占用 $8 \times 8 = \mathbf{64}$ **个 32-bit 寄存器**。
   - 交叉验算：$64\text{ regs/thread} \times 128\text{ threads/CTA} = 8192 = 128 \times 64$，准确无误。
3. **`(warp=2, lane=5, reg=3)` 的坐标正向推导**：
   由于 `order=[1, 0]`，**第 1 维（列）是内层快速变化维，第 0 维（行）是外层慢速变化维**，逐级做整除与取模展开：
   - **Warp 级**（`warps_per_cta = [4, 1]`，内维宽度 $1$）：
     $$\text{warp\_c} = 2 \bmod 1 = 0, \qquad \text{warp\_r} = \lfloor 2 / 1 \rfloor = 2$$
     单个 Warp 覆盖的形状为 $[2 \times 8,\; 4 \times 4] = [16,\; 16]$，故 Warp 2 起始基址为 `(row_w, col_w) = (2 * 16, 0 * 16) = (32, 0)`。
   - **Lane 级**（`threads_per_warp = [8, 4]`，内维宽度 $4$）：
     $$\text{lane\_c} = 5 \bmod 4 = 1, \qquad \text{lane\_r} = \lfloor 5 / 4 \rfloor = 1$$
     每条 Lane 覆盖 `[2, 4]` 子块，故 Lane 5 相对 Warp 起始偏移为 `(row_l, col_l) = (1 * 2, 1 * 4) = (2, 4)`。
   - **Register 级**（`size_per_thread = [2, 4]`，内维宽度 $4$）：
     $$\text{reg\_c} = 3 \bmod 4 = 3, \qquad \text{reg\_r} = \lfloor 3 / 4 \rfloor = 0$$
   - **合成最终逻辑坐标**：
     $$\text{row} = 32 + 2 + 0 = \mathbf{34}, \qquad \text{col} = 0 + 4 + 3 = \mathbf{7}$$
     即该寄存器精准映射到元素 **`(34, 7)`**。
4. **`32 × 16` 小张量的广播行为与物理开销**：
   - 张量形状 `[32, 16]` 相比基础块 `[64, 16]`，沿第 0 维的缩减比例为 $64 / 32 = 2$（第 1 维为 $1$，无需广播）。
   - Gluon 广播遵循**从最外层 `warps_per_cta` 开始**的规则：每个 Warp 负责 16 行，2 个 Warp 已足以覆盖全部 32 行（`[0..15]` 与 `[16..31]`）。因此在 `warps_per_cta[0] = 4` 中，Warp 编号按模 $2$ 折叠：**Warp 0 与 Warp 2 持有相同的 `[0..15]` 行副本，Warp 1 与 Warp 3 持有相同的 `[16..31]` 行副本**。
   - 尽管逻辑元素仅 $32 \times 16 = 512$ 个，但由于基础块每线程仍分配 8 个寄存器，整个 CTA 实际消耗的物理寄存器总数仍为 $8 \times 128 = \mathbf{1024}$ **个 32-bit 寄存器**（$2\times$ 广播冗余）。
{% enddetails %}
