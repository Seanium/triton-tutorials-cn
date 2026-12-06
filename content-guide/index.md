本指南是 **Triton & Gluon 官方教程（2026 主干最新版）** 的交互精学总览页。全站系统覆盖 `triton-lang/triton` 全部 **25 篇官方教程**（11 篇 Triton 核心与前沿内核 + 14 篇 Gluon 底层方言教程），沿着 **块级 SPMD 抽象 → HBM/SRAM/L2 带宽优化 → Hopper TMA/WGMMA → Blackwell `tcgen05`/TMEM/2-CTA 协同计算** 四级阶梯，帮你打通从 Python 高层算子编写到现代 GPU 微架构极限调优的完整工程知识栈。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">模块 I · Triton 核心编程（T01–T07）</div>
    <p>建立块级 SPMD 编程模型，掌握指针算术、片上 SRAM 融合（Softmax/LayerNorm/FlashAttention）、L2 Swizzle 分块、Philox 无状态随机与 Libdevice 外部扩展。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">模块 II · Triton 前沿内核（T08–T11）</div>
    <p>攻克生产级大模型核心算子：面向 MoE 的 Grouped GEMM、消除尾波量化的 Persistent TMA Matmul、微缩放 MXFP4/NVFP4 与核间重叠启动 PDL。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">模块 III · Gluon 底层方言（G01–G06）</div>
    <p>掀开 Triton 编译器黑箱，在 TTGIR 级别显式掌控张量 Layout 线性代数、`cp.async` / TMA 异步拷贝、`mbarrier` 同步、Hopper WGMMA 与 Blackwell `tcgen05`/TMEM。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">模块 IV · Blackwell 极限优化（G07–G14）</div>
    <p>手写逼近硬件峰值的终极内核：持久流水线、Warp Specialization、TMA Gather/Scatter、`tcgen05.cp`、微缩放底层 GEMM、CLC 动态窃取、Im2col 卷积与 2-CTA 协同。</p>
  </div>
</div>

## 全栈编译流水线：从 Triton / Gluon 到 Tensor Cores

理解本系列 25 篇教程最关键的视角，是看清 **Triton 与 Gluon 在同一条 MLIR 编译管线中所处的抽象切入点**。Triton 在高层 **TTIR** 入口接收与硬件无关的块级张量语义，依赖编译器 Pass 自动推导线程/寄存器布局与软件流水线；而 Gluon 直接在 **TTGIR（TritonGPU IR）** 层次向程序员暴露显式 Layout、SMEM/TMEM 内存空间与硬件异步指令，跳过不透明的启发式自动推导。

```text
+--------------------------------------------------------------------------------------+
|                            Python 前端与 JIT 基础设施                                |
|                                                                                      |
|   [ Triton DSL: @triton.jit ]                 [ Gluon DSL: @gluon.jit ]              |
|   - 隐式 Layout（无须关心线程-元素映射）        - 显式 Layout (Blocked/Swizzled/Linear)|
|   - 隐式 SMEM 分配与自动流水线调度              - 显式 SMEM / TMEM 分配与生命周期管理  |
|   - tl.load / tl.dot / tl.dot_scaled           - cp.async / TMA / mbarrier / WGMMA   |
|               |                                  tcgen05.mma / tcgen05.cp / CLC      |
|               v                                              |                       |
|   +-------------------------------+                          |                       |
|   |  TTIR (Triton IR · 硬件无关)   |                          |                       |
|   |  算子融合、代数化简、LICM      |                          |                       |
|   +---------------+---------------+                          |                       |
|                   |  ConvertTritonToTritonGPU                | 直接构造显式类型 IR    |
|                   | （编译器启发式自动推导 Layout/流水线）      |（确定性零黑箱控制）    |
|                   v                                          v                       |
|   +------------------------------------------------------------------------------+   |
|   |  TTGIR (TritonGPU IR · 显式硬件分布层)                                       |   |
|   |  - 寄存器布局: Blocked / Slice / DotOperand / LinearEncoding (含 CGA block)   |   |
|   |  - 片上存储:   SMEM (NVMMASharedLayout Swizzle) / TMEM (Blackwell 256 KB/SM) |   |
|   |  - 异步并发:   Warp Specialization (setmaxnreg) / mbarrier / TMA Multicast   |   |
|   +--------------------------------------+---------------------------------------+   |
|                                          v                                           |
|   +------------------------------------------------------------------------------+   |
|   |  LLVM IR (NVVM / AMDGPU Dialect)  --->  PTX 8.x (SM80/90/100) / GCN ISA      |   |
|   +--------------------------------------+---------------------------------------+   |
|                                          v                                           |
|   +------------------------------------------------------------------------------+   |
|   |  GPU 硬件执行单元与存储层次                                                  |   |
|   |  HBM3e <-> L2 Cache <-> TMA / DSMEM <-> SMEM (228 KB) <-> TMEM (256 KB)      |   |
|   |                         +--> Register File (256 KB/SM) <-> Tensor Cores      |   |
|   |                              (Ampere mma.sync / Hopper WGMMA / B200 tcgen05) |   |
|   +------------------------------------------------------------------------------+   |
+--------------------------------------------------------------------------------------+
```

<div class="callout" markdown="1">
**核心架构洞察**：Triton 与 Gluon 并非替代关系，而是**同一编译栈上的生产力与控制力谱系**。90% 的融合算子（Softmax、LayerNorm、RoPE、标准 FlashAttention、常规 GEMM）在 Triton 层即可达到硬件峰值的 85%–95%；但当面临极限形状、多级异步流水线寄存器溢出、非标准微缩放 Layout、Blackwell TMEM 精密编排或 2-CTA 协同矩阵乘时，Gluon 允许你在不离开 Python/MLIR 生态的前提下，精确控制最后 10%–30% 的硬件红利。
</div>

## 交互架构演进：Ampere → Hopper → Blackwell 与 Triton vs Gluon 边界

点击下方交互面板，切换三代 NVIDIA 旗舰微架构（Ampere / Hopper / Blackwell）并拖动流水线缓冲深度 `num_stages`，直观观察 **异步搬运引擎、矩阵乘指令、累加器存储介质（RF vs TMEM）、Warp 寄存器配比以及单 SM 共享内存容量红线** 的演进规律：

<div data-widget="triton-gluon-pipeline"></div>

下表从五个关键系统维度，精准界定 **Triton 自动编译** 与 **Gluon 显式控制** 的工程权衡：

| 控制维度 | Triton（`@triton.jit` · 模块 I & II） | Gluon（`@gluon.jit` · 模块 III & IV） | 性能影响机制 |
| :--- | :--- | :--- | :--- |
| **张量与线程布局** | 编译器自动在 TTIR → TTGIR 阶段插入 Layout 及 `convert_layout` | 开发者显式声明 `BlockedLayout`、`NVMMASharedLayout`、`LinearEncoding` | 避免编译器在关键内循环插入高代价跨 Warp SMEM 重排 |
| **片上内存分配** | 自动推导 SMEM 缓冲区大小与 Bank Conflict Swizzle | 显式 `allocate_shared_memory` / `allocate_tensor_memory` 管理生命周期与复用 | 精确压榨 228 KB SMEM 与 256 KB TMEM，消除寄存器溢出（Spill） |
| **数据搬运与同步** | 通过 `num_stages` 提示编译器自动生成 `cp.async` 或 TMA 流水线 | 显式控制 `tma.async_copy_global_to_shared`、`mbarrier` 阶段翻转（Phase Parity） | 实现跨输出 Tile 无缝流水、Prologue/Epilogue 完全重叠与零空泡 |
| **Warp 角色分工** | 依赖 `warp_specialize=True` 启发式自动切分 | 显式 `gl.warp_specialize` 定义 TMA Producer、MMA Consumer 与 Epilogue 分区 | 按角色定制寄存器配额（如 Producer 40 / Consumer 232），提升指令级并发 |
| **前沿硬件原语** | 需等待高层抽象成熟（如 `tl.dot_scaled`、`TensorDescriptor`） | 第一时间直通 `tcgen05.cp`、TMA Gather4/Im2col、CLC 与 2-CTA Multicast | 面向 Blackwell SM100+ 硬件特性的零延迟算法-硬件协同设计 |

## Roofline 瓶颈与 L2 分组调度直觉

贯穿模块 I 至模块 IV 的底层主线始终只有两条：**访存带宽受限（Memory-Bound）算子如何通过片上驻留削减 HBM 往返**，以及 **计算受限（Compute-Bound）算子如何通过数据复用与异步隐藏延迟喂饱 Tensor Cores**。

对于规模为 $M \times K$ 与 $K \times N$ 的矩阵乘 $C = A B$，总浮点运算量与理想数据搬运量决定的算术强度（Arithmetic Intensity）为：

$$
\mathrm{AI}_{\mathrm{GEMM}}(B_M, B_N) = \frac{2 B_M B_N K}{\left(B_M K + B_N K\right) \cdot b} = \frac{2}{b} \cdot \frac{B_M B_N}{B_M + B_N}
$$

其中 $b$ 为元素字节宽（FP16/BF16 为 $2\text{ B}$，FP8 为 $1\text{ B}$，FP4 为 $0.5\text{ B}$）。该式揭示了一个关键几何约束：在固定片上面积 $B_M + B_N$ 或固定并发 CTA 数量下，只有当同时活跃的输出块在 $(M, N)$ 平面上呈**近正方形聚集**时，算术强度（及 L2 Cache 命中率）才达到极大值。这就是 [Tutorial 03](03-matrix-multiplication/) 引入 `GROUP_SIZE_M` 分组调度的根本数学动机：

![分组调度与行优先调度下的 L2 Cache 块复用对比：在 GEMM 网格调度中引入 GROUP_SIZE_M 分组，使并发执行的 Program 在 L2 Cache 中高频复用同一批 A 行块与 B 列块](/assets/images/grouped_vs_row_major_ordering.png)

- **行优先调度（$G = 1$）**：前 9 个并发 CTA 沿 $N$ 方向平铺，加载 1 个 $A$ 行块和 9 个 $B$ 列块，共读取 $1 + 9 = 10$ 块，复用比仅为 $9/10 = 0.9\times$。
- **分组调度（$G = 3$）**：前 9 个并发 CTA 构成 $3 \times 3$ 正方形网格，仅需加载 3 个 $A$ 行块和 3 个 $B$ 列块，共读取 $3 + 3 = 6$ 块，L2 读取量直接缩减 $40\%$，复用比提升至 $9/6 = 1.5\times$。随着芯片 SM 并发规模增至上百个 CTA（如 H100 132 SM / B200 148+ SM），分组调度的 L2 命中率增益是达成接近硬件峰值 TFLOPS 的前提。

## 全 25 篇教程系统知识地图（Syllabus）

下表涵盖全部 25 篇独立教程，点击教程标题可直接进入对应的**交互精学版**单页（含完整公式展开、硬件图解、代码逐行剖析与自测题）：

| 编号 | 教程名称（交互精学版） | 核心解决的硬件瓶颈 | 关键抽象 / 指令原语 | 目标架构 |
| :--- | :--- | :--- | :--- | :--- |
| **T01** | [01 向量加法（Vector Addition）](01-vector-add/) | 建立 SPMD 网格映射与合并访存基础 | `tl.program_id`、`tl.arange`、`mask`、`triton.cdiv` | 全平台 |
| **T02** | [02 融合 Softmax（Fused Softmax）](02-fused-softmax/) | Eager 多 Kernel 导致 $8MN$ HBM 往返 | 片上 SRAM 单行驻留（$2MN$）、Occupancy 持久循环 | 全平台 |
| **T03** | [03 矩阵乘法与 L2 Swizzle](03-matrix-multiplication/) | 朴素行优先调度 L2 抖动与计算未饱和 | 二维分块、`GROUP_SIZE_M`、`@triton.autotune`、`tl.dot` | 全平台 |
| **T04** | [04 低显存 Dropout（Philox）](04-low-memory-dropout/) | 传统 Dropout 反向需保存全尺寸掩码张量 | `tl.rand` 无状态并行 Philox PRNG、单整型 Seed 重算 | 全平台 |
| **T05** | [05 融合 LayerNorm 前反向](05-layer-norm/) | 反向参数梯度跨行归约带宽与原子竞争 | 前向/反向 $\mathrm{d}x$ 融合、自旋锁 + 两阶段 $\mathrm{d}w/\mathrm{d}b$ 归约 | 全平台 |
| **T06** | [06 融合注意力（FlashAttention）](06-fused-attention/) | 标准 Attention $O(N^2)$ 中间矩阵 HBM 读写 | 在线 Safe Softmax、因果块裁剪、TMA/FP8/反向重计算 | SM80–SM100 |
| **T07** | [07 外部 Libdevice 函数扩展](07-extern-functions/) | Triton 内置数学库未覆盖的特殊函数需求 | `tl.extra.cuda.libdevice`、自定义 LLVM Bitcode 链接 | CUDA / HIP |
| **T08** | [08 分组矩阵乘法（Grouped GEMM）](08-grouped-gemm/) | MoE 多专家小矩阵逐个启动开销与 SM 闲置 | 设备端指针/维度表、单 Kernel 持久跨组 Tile 调度 | SM80–SM100 |
| **T09** | [09 持久 GEMM 与 TMA 流水线](09-persistent-matmul/) | 尾波量化（Wave Quantization）与寻址开销 | Persistent 循环、`TensorDescriptor` TMA、Warp Spec、Epilogue 子分块 | SM90 / SM100 |
| **T10** | [10 块缩放 GEMM（MXFP4/NVFP4）](10-block-scaled-matmul/) | 低比特量化精度损失与缩放因子访存错位 | `tl.dot_scaled`、Scale 5D 预重排、OCP MX / NVFP4 | SM100 / CDNA4 |
| **T11** | [11 程序化依赖启动（PDL）](11-programmatic-dependent-launch/) | 串行 Kernel 间同步屏障导致的尾声/序言空泡 | `launch_pdl=True`、`gdc_launch_dependents`、`gdc_wait` | SM90 / SM100 |
| **G01** | [G01 Gluon 底层方言导论](gluon-01-intro/) | 突破 Triton 编译器黑箱、进入 TTGIR 显式编程 | `@gluon.jit`、`gl.load`/`gl.store`、与 `@triton.autotune` 协同 | SM80–SM100 |
| **G02** | [G02 显式张量布局与线性代数](gluon-02-layouts/) | 隐式 Layout 转换开销与 SMEM Bank Conflict | `BlockedLayout`、`NVMMASharedLayout`、`LinearEncoding` | SM80–SM100 |
| **G03** | [G03 `cp.async` 异步拷贝流水线](gluon-03-async-copy/) | 同步访存停顿与寄存器中转压力 | `cp.async` 绕过寄存器直写 SMEM、`commit`/`wait_group` | SM80+ |
| **G04** | [G04 TMA 异步拷贝与 `mbarrier`](gluon-04-tma/) | 线程级地址算术与越界预测指令开销 | `TensorDescriptor` 硬件寻址、`mbarrier` 事务字节计数 | SM90+ |
| **G05** | [G05 Hopper WGMMA 异步矩阵乘](gluon-05-wgmma/) | 单 Warp 同步 MMA 吞吐不足与指令发射瓶颈 | 4-Warp Warpgroup 异步 WGMMA、SMEM 描述符流水重叠 | SM90 |
| **G06** | [G06 Blackwell `tcgen05` 与 TMEM](gluon-06-tcgen05/) | 累加器挤占寄存器堆导致的 Spill 与 Tile 受限 | 单线程发射 `tcgen05_mma`、256 KB 专用 TMEM 分配与读写 | SM100 |
| **G07** | [G07 Gluon 持久内核调度](gluon-07-persistence/) | 多输出 Tile 切换处的流水线排空与重建空泡 | 持久主循环、跨 Tile 无缝 Prologue/Epilogue 重叠 | SM90 / SM100 |
| **G08** | [G08 Warp Specialization 角色分离](gluon-08-warp-specialization/) | 全 Warp 均分寄存器导致访存与计算互相掣肘 | `gl.warp_specialize`、异步环形队列双屏障、动态寄存器配比 | SM90 / SM100 |
| **G09** | [G09 TMA Gather / Scatter 非连续访存](gluon-09-tma-gather-scatter/) | Embedding / MoE 稀疏索引行搬运退化为标量访存 | Blackwell TMA Gather4/Scatter4 异步硬件索引指令 | SM100 |
| **G10** | [G10 `tcgen05.cp`（SMEM 直通 TMEM）](gluon-10-tcgen05-copy/) | 缩放因子或数据经寄存器中转进入 TMEM 的带宽浪费 | `tcgen05.cp` 异步旁路拷贝（SMEM → TMEM 零占寄存器） | SM100 |
| **G11** | [G11 `tcgen05.mma.scaled` 底层微缩放](gluon-11-tcgen05-mma-scaled/) | 低比特 MXFP4/NVFP4 下微缩放因子装填与计算失配 | TMEM Scale Layout、`tcgen05.cp` + `tcgen05.mma.scaled` 流水线 | SM100 |
| **G12** | [G12 Blackwell CLC 硬件动态调度](gluon-12-cluster-launch-control/) | 静态持久调度在不规则负载/SM 异构耗时下的长尾 | Cluster Launch Control（`clc.try_cancel` / `is_canceled`） | SM100 |
| **G13** | [G13 TMA Im2col 硬件隐式卷积](gluon-13-conv-im2col/) | 显式 Im2col 导致数倍显存膨胀与带宽浪费 | 5D TMA Im2col 硬件描述符映射、边界自动补零 + `tcgen05` | SM90 / SM100 |
| **G14** | [G14 Blackwell 2-CTA 协同 GEMM](gluon-14-multicta/) | 单 SM 共享内存与 HBM 带宽上限制约超大 Tile | CGA Cluster、TMA Multicast、DSMEM 与 2-CTA 协同 `tcgen05` | SM100 |

## 按角色定制的三条学习路线

根据你的工程背景与当前目标，建议沿以下三条路线高效推进，不必机械平均用力：

### 路线 A · Triton 入门者（算法工程师 / ML 研究员）
- **目标**：能够独立将 PyTorch Eager 中访存受限的自定义算子改写为接近带宽极限的融合 Triton Kernel，并正确编写数值测试与性能基准。
- **核心路径**：[T01 向量加法](01-vector-add/) → [T02 融合 Softmax](02-fused-softmax/) → [T04 低显存 Dropout](04-low-memory-dropout/) → [T05 融合 LayerNorm](05-layer-norm/) → [T07 外部 Libdevice](07-extern-functions/)。
- **里程碑检验**：能够手算任意逐行融合算子的 HBM 读写字节数与理论加速比，正确处理非 2 的幂维度的 `mask` 与前反向两阶段归约。

### 路线 B · 生产级内核工程师（推理引擎 / 训练框架研发）
- **目标**：深入掌握大模型 Attention、MoE Grouped GEMM、低比特量化矩阵乘与 Hopper/Blackwell 生产内核调优。
- **核心路径**：在路线 A 基础上深入 [T03 矩阵乘法与 L2 Swizzle](03-matrix-multiplication/) → [T06 FlashAttention](06-fused-attention/) → [T08 Grouped GEMM](08-grouped-gemm/) → [T09 Persistent Matmul](09-persistent-matmul/) → [T10 Block-Scaled Matmul](10-block-scaled-matmul/) → [T11 PDL](11-programmatic-dependent-launch/)。
- **里程碑检验**：能够针对特定 GPU（A100/H100/B200）设计 `@triton.autotune` 搜索空间，消除 Wave Quantization，并正确构建 MXFP4/NVFP4 的 5D Scale Tensor 预重排布局。

### 路线 C · Hopper / Blackwell Gluon 底层架构专家（AI 系统编译器 / 极限算子开发）
- **目标**：掌握 MLIR TTGIR 显式布局线性代数与 SM90/SM100 全部异步硬件原语，具备手写媲美 CUTLASS / cuBLAS 级内核的能力。
- **核心路径**：[G01 导论](gluon-01-intro/) → [G02 显式 Layout](gluon-02-layouts/) → [G03 `cp.async`](gluon-03-async-copy/) → [G04 TMA](gluon-04-tma/) → [G05 Hopper WGMMA](gluon-05-wgmma/) → [G06 Blackwell `tcgen05` & TMEM](gluon-06-tcgen05/) → [G07 持久调度](gluon-07-persistence/) → [G08 Warp Specialization](gluon-08-warp-specialization/) → 按需精研 [G09 Gather/Scatter](gluon-09-tma-gather-scatter/)、[G10 `tcgen05.cp`](gluon-10-tcgen05-copy/)、[G11 微缩放](gluon-11-tcgen05-mma-scaled/)、[G12 CLC](gluon-12-cluster-launch-control/)、[G13 Im2col 卷积](gluon-13-conv-im2col/)、[G14 2-CTA 协同](gluon-14-multicta/)。
- **里程碑检验**：能够手推 `LinearEncoding` 的基向量映射与 Bank Conflict 条件，精确核算单 SM 的 SMEM/TMEM/Register 预算，并独立编排带 `mbarrier` 阶段翻转的 Producer-Consumer 异步环形流水线。

## 架构与硬件自测诊断题

在开启具体章节前，建议先完成下面三道涵盖 Roofline 分析、SMEM 流水线容量与 Blackwell TMEM 架构收益的工程诊断题，校验自己的硬件定量直觉：

{% details 诊断题 1：H100 SXM 上 Fused Softmax 与 FP16 GEMM 的 Roofline 边界定量判断 %}
**问题**：NVIDIA H100 SXM 的 FP16 Tensor Core 峰值算力为 $P_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 显存带宽为 $B_{\text{peak}} = 3350\text{ GB/s}$。
1. 计算该架构的硬件算术强度拐点（Ridge Point）$I_{\text{ridge}}$；
2. 对于形状为 $(M, N) = (4096, 4096)$ 的 FP16 Softmax，融合前后分别需要多少 HBM 访存量？融合后属于访存受限还是计算受限？
3. 对于 FP16 GEMM，单个 CTA 采用 $B_M = B_N = 128$ 分块，其片上算术强度是否足以跨过 Ridge Point？

**完整推导**：

1. **硬件拐点（Ridge Point）**：
$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{peak}}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ B/s}} \approx 295.2\text{ FLOP/B}
$$
即每从 HBM 搬运 $1\text{ Byte}$ 数据，至少需要完成约 $295$ 次浮点运算，才有可能饱和 H100 的 FP16 Tensor Core。

2. **Fused Softmax 访存与瓶颈**：
   - 未融合的 Eager PyTorch 序列（`max` 读 $MN$ 写 $M$、`sub` 读 $MN+M$ 写 $MN$、`exp` 读 $MN$ 写 $MN$、`sum` 读 $MN$ 写 $M$、`div` 读 $MN+M$ 写 $MN$）总计读写约 $8MN$ 个元素（FP16 下约 $8 \times 4096^2 \times 2\text{ B} \approx 268.4\text{ MB}$）。
   - [Tutorial 02](02-fused-softmax/) 融合后仅需 1 读 1 写，即 $2MN$ 个元素（$67.1\text{ MB}$），理论带宽加速比达 $4.0\times$。
   - 即使融合后，每元素约 $5\text{ FLOP}$（max、sub、exp、sum、div），访存 $4\text{ B}$（读 $2\text{ B}$ + 写 $2\text{ B}$），算术强度仅为：
$$
I_{\text{softmax}} = \frac{5\text{ FLOP}}{4\text{ B}} = 1.25\text{ FLOP/B} \ll 295.2\text{ FLOP/B}
$$
   - 因此 Fused Softmax 仍高度属于**访存带宽受限（Memory-Bound）**，优化的核心永远是减少 HBM 往返并最大化合并带宽利用率。

3. **FP16 GEMM 分块算术强度**：
   - 当 $B_M = B_N = 128$、$b = 2\text{ B}$ 时，单个输出 Tile 沿 $K$ 维归约的算术强度为：
$$
\mathrm{AI}_{\mathrm{GEMM}}(128, 128) = \frac{2}{2} \cdot \frac{128 \times 128}{128 + 128} = 64\text{ FLOP/B}
$$
   - 仅靠单个 $128 \times 128$ Tile 的片上复用（$64\text{ FLOP/B}$）**仍远低于** H100 的 HBM 拐点 $295.2\text{ FLOP/B}$！必须依赖：
     - **更大分块**（如 $128 \times 256$ 或 2-CTA $256 \times 256$）与 **L2 Cache 分组调度（`GROUP_SIZE_M`）** 将跨 CTA 复用后的有效 HBM 算术强度放大 $4\times$–$8\times$；
     - **多级异步流水线（TMA + WGMMA / `tcgen05`）** 隐藏 L2/HBM 访存延迟。
{% enddetails %}

{% details 诊断题 2：多级流水线 `num_stages` 与单 SM 共享内存容量红线核算 %}
**问题**：在 Hopper（单 SM 最大可配置 SMEM $= 228\text{ KB}$）上执行 FP16 GEMM，单个 CTA 的分块尺寸为 $B_M = 128, B_N = 256, B_K = 64$。
1. 若不使用 2-CTA 拆分，单个流水线阶段（Stage）的 $A$ 块与 $B$ 块共占用多少 KB 共享内存？最多能开启几级流水线 `num_stages`？
2. 当 `num_stages` 受限导致无法完全隐藏 HBM 延迟时，[G14 Multi-CTA](gluon-14-multicta/) 的 2-CTA 协同机制如何打破这一容量红线？

**完整推导**：

1. **单 Stage 共享内存占用**：
   - $A$ 块：$128 \times 64 \times 2\text{ B} = 16\,384\text{ B} = 16\text{ KB}$；
   - $B$ 块：$64 \times 256 \times 2\text{ B} = 32\,768\text{ B} = 32\text{ KB}$；
   - 单 Stage 合计：$16 + 32 = 48\text{ KB}$。
   - 若还需预留约 $16\text{ KB}$–$32\text{ KB}$ 用于 Epilogue SMEM 中转与 `mbarrier` 元数据，剩余可用于主循环双/多缓冲的 SMEM 约 $196\text{ KB}$：
$$
\text{num\_stages}_{\max} = \left\lfloor \frac{196\text{ KB}}{48\text{ KB}} \right\rfloor = 4
$$
   - 倘若将 $B_M$ 扩大至 $256$，单 Stage 将暴涨至 $(32 + 32) = 64\text{ KB}$，最多仅剩 $3$ 级缓冲，流水线深度大幅缩水。

2. **Blackwell 2-CTA 协同破局**：
   - 在 Blackwell 的 2-CTA `tcgen05.mma` 模式下，两个位于同一 Cluster 内的 CTA 协作完成 $256 \times 256$ 输出块的计算：
     - CTA 0 仅在本地 SMEM 存放 $A$ 的上半块（$128 \times 64 = 16\text{ KB}$）与 $B$ 的左半块（$64 \times 128 = 16\text{ KB}$）；
     - CTA 1 仅在本地 SMEM 存放 $A$ 的下半块（$16\text{ KB}$）与 $B$ 的右半块（$16\text{ KB}$）；
     - 硬件在执行 2-CTA `tcgen05` 时通过 Cluster 内部高速互连跨 SM 读取对端 SMEM 中的另一半操作数。
   - 结果：每个 SM 单 Stage 仅占用 $32\text{ KB}$（而非 $64\text{ KB}$），等效将 SMEM 压力减半，在维持 $256 \times 256$ 超大算术强度的同时可轻松开启 $5$–$6$ 级深度流水线，且通过 TMA Multicast 进一步削减 HBM 重复读取。
{% enddetails %}

{% details 诊断题 3：为什么 Blackwell 将累加器移入 256 KB 专用 TMEM 后彻底解放了寄存器瓶颈？ %}
**问题**：计算一个 $128 \times 256$ 的 FP32 累加器矩阵总共占用的存储空间，并对比 Hopper（累加器驻留 Register File）与 Blackwell（累加器驻留 TMEM）下，一个 4-Warp（128 线程）Consumer Warpgroup 面临的寄存器压力差异。

**完整推导**：

1. **累加器总容量**：
$$
\text{Acc Size} = 128 \times 256 \times 4\text{ B (FP32)} = 131\,072\text{ B} = 128\text{ KB}
$$

2. **Hopper（SM90）上的寄存器压力**：
   - NVIDIA GPU 每个 SM 的总寄存器堆（Register File）容量为 $65\,536$ 个 32-bit 寄存器 $= 256\text{ KB}$，且硬件架构限制**单个线程最多持有 255 个 32-bit 寄存器**。
   - 若 1 个 Consumer Warpgroup（128 线程）独自承载 $128 \times 256$ 的 FP32 累加器，仅累加器本身就占去：
$$
\frac{131\,072\text{ B}}{128\text{ threads} \times 4\text{ B/reg}} = 256\text{ regs/thread} > 255\text{ regs/thread}
$$
   - 这直接突破了单线程 255 寄存器的硬件上限！因此在 Hopper 上，要么必须将单个输出块拆给两个 Consumer Warpgroup（256 线程，共占满 256 KB 寄存器堆并压缩 Producer 寄存器至 24–40 个），要么缩小分块尺寸，且几乎无法在同一时间双缓冲两组累加器以完全重叠 Epilogue 与下一 Tile 的 MMA。

3. **Blackwell（SM100）上的 TMEM 架构解耦**：
   - Blackwell 为每个 SM 新增了独立的 **256 KB Tensor Memory（TMEM，按 128 lanes $\times$ 512 columns $\times$ 32-bit 组织）**，专门供 `tcgen05` 异步指令读写累加器。
   - 存放一个 $128 \times 256$ FP32 累加器仅消耗 256 KB TMEM 的恰好一半（$128\text{ KB}$），因此 **同一块 TMEM 内甚至可以天然放置双缓冲累加器（Ping-Pong 2 个 $128 \times 256$ 块）**，让 Epilogue Warp 读出上一轮累加器并执行量化/写回的同时，`tcgen05` 并发向另一半 TMEM 持续累加下一 Tile。
   - 更关键的是，累加器在 MMA 主循环期间**占用 0 个通用寄存器**，彻底消除 Register Spill，这也是 [G06](gluon-06-tcgen05/)、[G08](gluon-08-warp-specialization/) 与 [G11](gluon-11-tcgen05-mma-scaled/) 能够构建高并发多分区异步流水线的硬件基石。
{% enddetails %}
