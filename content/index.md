本系列完整收录并精译自开源仓库 [triton-lang/triton](https://github.com/triton-lang/triton/tree/main/python/tutorials)（2026 年 `main` 主干）的全部 **25 篇官方教程**，涵盖 **11 篇 Triton 核心与前沿内核教程（01–11）** 以及 **14 篇 Gluon 底层 GPU 方言教程（G01–G14）**。每一篇均保留完整可运行的官方 Python/Triton/Gluon 源码、基准测试脚本与性能图表，并按原汁原味的工程语义译为权威中文。

<div class="callout" markdown="1">
**双版本阅读说明**：你当前正在阅读**源码精译版（Full Translation Edition）**，重点忠实还原官方教程的完整叙事、全部代码清单、命令行参数与实测基准。若希望结合交互式模拟器、硬件微架构图解、Roofline / Layout 线性代数推导与排障自测题系统掌握底层原理，可随时点击右上角切换至 **[交互精学版](./guide/)**。
</div>

## 官方教程总览与环境依赖（`README.rst` 原文精译）

以下是官方教程集（`python/tutorials/README.rst`）的原始导言与依赖安装指引：

> 本目录汇集了使用 Triton 编写各类基础与高性能 GPU 算子的官方教程画廊（Gallery）。建议从最简单的算子起步，按编号顺序循序渐进地阅读与实践。
>
> 如需安装运行本系列教程所需的 Python 依赖，请在 `triton` 源码根目录下执行：

```bash
cd triton
pip install -r python/tutorials/requirements.txt
```

在 2026 年主干版本中，官方教程体系由两大递进层次构成：

1. **Triton 标准高层块级编程（`python/tutorials/01`–`11`）**：基于块级（Tile-based）SPMD 编程模型，开发者通过 `@triton.jit` 声明程序块（Program）对张量分块的计算逻辑，将线程映射、共享内存（SMEM）分配、Bank Conflict 消除、软件流水线与指令调度交由 Triton 编译器自动完成。教程覆盖从向量加法、融合 Softmax/LayerNorm/FlashAttention 到 MoE 分组 GEMM、TMA 持久矩阵乘、微缩放 MXFP4/NVFP4 以及程序化依赖启动（PDL）等全谱系生产内核。
2. **Gluon 底层显式硬件方言（`python/tutorials/gluon/01`–`14`）**：Gluon（`triton.experimental.gluon`）与 Triton 共享同一套 Python 前端与 MLIR/LLVM 编译基础设施，但将原本隐藏在编译器内部的 **显式张量布局（Layouts）**、**显式共享内存与片上张量内存（SMEM / TMEM）分配**、**异步数据搬运（`cp.async` / TMA / `mbarrier`）**、**Warp Specialization** 以及 **Hopper WGMMA / Blackwell `tcgen05` / CLC / 2-CTA Multi-CTA** 等底层硬件原语直接暴露给开发者，使高级工程师能够在不退回手写 PTX/CUTLASS C++ 模板的前提下，精细压榨现代 GPU 硬件极限。

![分组调度与行优先调度下的 L2 Cache 块复用对比：通过 GROUP_SIZE_M 将并发 CTA 聚集为近正方形子矩阵块，显著减少 A 与 B 矩阵块从 HBM 到 L2 的重复加载](/assets/images/grouped_vs_row_major_ordering.png)

## 硬件与运行环境要求

不同教程依赖的 GPU 微架构特性存在差异。下表列出了运行全部 25 篇教程所需的计算能力（Compute Capability）与后端支持：

| 教程范围 | 目标架构 / 计算能力 | 关键硬件特性依赖 | 说明 |
| :--- | :--- | :--- | :--- |
| `01`–`05`, `07`, `08`, `G01`–`G03` | NVIDIA SM80+（Ampere 及以上）或 AMD CDNA2/3 | Tensor Cores / MFMA、`cp.async`、Libdevice | 通用性强，可在 A100/RTX 30/40/H100/B200 及 MI250/MI300 上运行 |
| `06`, `09`, `11`, `G04`, `G05`, `G07`, `G08` | NVIDIA SM90+（Hopper 及以上） | TMA（Tensor Memory Accelerator）、WGMMA、Warp Specialization、PDL（`griddepcontrol`） | `06` 与 `09` 同时包含面向 Ampere/CDNA 的回退路径 |
| `10`, `G06`, `G09`–`G14` | NVIDIA SM100+（Blackwell）及部分 AMD CDNA4 | 第五代张量核 `tcgen05`、256 KB 专用 TMEM、微缩放 FP4/FP8、TMA Gather/Scatter/Im2col、CLC、2-CTA Cluster | 需要 CUDA 12.8+、PTX 8.7+ 及最新 Triton Nightly / `main` 构建 |

运行方式说明：
- **标准 Triton 教程（`01`–`11`）**：大多以独立可执行脚本形式提供（`python 03-matrix-multiplication.py`），内置正确性验证与 `@triton.testing.perf_report` 基准绘图；其中 `10-block-scaled-matmul.py` 支持 `--format nvfp4|mxfp4|mxfp8` 与 `--clc`、`--bench` 等 CLI 参数。
- **Gluon 教程（`G01`–`G14`）**：同时兼容 `pytest` 单元测试驱动（如 `pytest gluon/01-intro.py`）与直接运行基准测试（如 `python gluon/06-tcgen05.py`）。

## 全部 25 篇官方教程完整目录

### 模块 I · Triton 核心编程教程（01–07）

从零建立 Triton 块级 SPMD 编程直觉，覆盖指针算术、边界掩码、片上 SRAM 融合、L2 Cache 分组调度、无状态伪随机数生成、前反向融合归约、FlashAttention-2 在线 Softmax 以及外部 LLVM Bitcode / Libdevice 扩展。

| 编号 | 教程页面（点击阅读） | 上游源码路径 | 核心原语与关键技术 |
| :--- | :--- | :--- | :--- |
| **T01** | [01 向量加法（Vector Addition）](01-vector-add/) | `python/tutorials/01-vector-add.py` | `@triton.jit`、`tl.program_id`、`tl.arange`、越界 `mask`、`triton.cdiv` 与 `perf_report` 基准测试 |
| **T02** | [02 融合 Softmax（Fused Softmax）](02-fused-softmax/) | `python/tutorials/02-fused-softmax.py` | 算子融合将 HBM 访存从 $8MN$ 降至 $2MN$、单行片上 SRAM 驻留、静态编译预热与 Occupancy 驱动持久行循环 |
| **T03** | [03 矩阵乘法与 L2 Swizzle（GEMM）](03-matrix-multiplication/) | `python/tutorials/03-matrix-multiplication.py` | 二维分块矩阵乘、`GROUP_SIZE_M` L2 Cache 分组重排、`@triton.autotune` 搜索空间与 FP8 累加 |
| **T04** | [04 低显存 Dropout（Seeded Philox）](04-low-memory-dropout/) | `python/tutorials/04-low-memory-dropout.py` | `tl.rand` 并行 Philox PRNG，以单个整型种子替代全尺寸二进制掩码张量，大幅削减激活显存 |
| **T05** | [05 融合 LayerNorm 前反向](05-layer-norm/) | `python/tutorials/05-layer-norm.py` | 前向均值/方差融合、反向 $\mathrm{d}x$ 单遍计算、基于原子自旋锁（Spin-Lock）的两阶段 $\mathrm{d}w/\mathrm{d}b$ 并行归约 |
| **T06** | [06 融合注意力（Fused FlashAttention）](06-fused-attention/) | `python/tutorials/06-fused-attention.py` | 在线 Safe Softmax 重缩放、因果掩码分块跳算、Hopper TMA/Warp Specialization、FP8 前向与重计算反向 |
| **T07** | [07 外部 Libdevice 函数扩展](07-extern-functions/) | `python/tutorials/07-extern-functions.py` | `tl.extra.cuda.libdevice`、`tl.extra.hip.libdevice` 与自定义 LLVM Bitcode / `extern_elementwise` 链接机制 |

### 模块 II · Triton 前沿内核工程（08–11）

聚焦大模型 MoE 推理训练与 Hopper/Blackwell 旗舰卡上的前沿内核技术，涵盖多尺寸分组矩阵乘、消除 Wave Quantization 的持久 GEMM、硬件微缩放低比特计算与核间重叠启动。

| 编号 | 教程页面（点击阅读） | 上游源码路径 | 核心原语与关键技术 |
| :--- | :--- | :--- | :--- |
| **T08** | [08 分组矩阵乘法（Grouped GEMM）](08-grouped-gemm/) | `python/tutorials/08-grouped-gemm.py` | 设备端指针表与尺寸表、单 Kernel 融合多组异构尺寸 GEMM、持久 Tile 动态分配，面向 MoE 专家并行 |
| **T09** | [09 持久 GEMM 与 TMA 流水线](09-persistent-matmul/) | `python/tutorials/09-persistent-matmul.py` | Persistent Kernel 消除尾波量化、主机/设备端 `TensorDescriptor` TMA 异步拷贝、Warp Specialization 与 Epilogue 子分块 |
| **T10** | [10 块缩放 GEMM（MXFP8 / MXFP4 / NVFP4）](10-block-scaled-matmul/) | `python/tutorials/10-block-scaled-matmul.py` | OCP Microscaling 与 NVFP4 协议、Scale Tensor 5D 预重排布局、`tl.dot_scaled` 与 Blackwell 第五代张量核 / AMD CDNA4 加速 |
| **T11** | [11 程序化依赖启动（PDL）](11-programmatic-dependent-launch/) | `python/tutorials/11-programmatic-dependent-launch.py` | Hopper/Blackwell `launch_pdl=True`、`tl.extra.cuda.gdc_launch_dependents()` 与 `gdc_wait()` 实现相邻 Kernel 尾声与序言硬件重叠 |

### 模块 III · Gluon 底层方言与内存布局（G01–G06）

正式进入 Triton 底层显式方言 Gluon（`@gluon.jit`）。本模块自底向上剖析显式张量布局数学、异步拷贝指令、TMA 硬件屏障与两代张量核（Hopper WGMMA 与 Blackwell `tcgen05` / TMEM）的显式编排。

| 编号 | 教程页面（点击阅读） | 上游源码路径 | 核心原语与关键技术 |
| :--- | :--- | :--- | :--- |
| **G01** | [G01 Gluon 底层方言导论](gluon-01-intro/) | `python/tutorials/gluon/01-intro.py` | `@gluon.jit`、Triton 与 Gluon 的编译边界、`gl.load`/`gl.store` 标量与 1D 拷贝内核及 `@triton.autotune` 集成 |
| **G02** | [G02 显式张量布局与线性代数](gluon-02-layouts/) | `python/tutorials/gluon/02-layouts.py` | `BlockedLayout`、`SliceLayout`、`NVMMASharedLayout`、Linear Layout 数学基向量、SMEM Bank Conflict Swizzle 与 Layout 转换代价 |
| **G03** | [G03 `cp.async` 异步拷贝流水线](gluon-03-async-copy/) | `python/tutorials/gluon/03-async-copy.py` | Ampere 级绕过寄存器直写 SMEM、`cp.async` 异步提交/等待组（`commit_group`/`wait_group`）与多级软件流水线主循环 |
| **G04** | [G04 TMA 异步拷贝与 `mbarrier`](gluon-04-tma/) | `python/tutorials/gluon/04-tma.py` | `TensorDescriptor` 硬件多维张量寻址与越界零填充、`mbarrier` 事务字节计数（`expect_barrier`）与零地址算术拷贝 |
| **G05** | [G05 Hopper WGMMA 异步矩阵乘](gluon-05-wgmma/) | `python/tutorials/gluon/05-wgmma.py` | 4-Warp Warpgroup 异步矩阵乘、共享内存矩阵描述符、WGMMA 流水线深度重叠与寄存器累加器显式布局 |
| **G06** | [G06 Blackwell `tcgen05` 与 TMEM](gluon-06-tcgen05/) | `python/tutorials/gluon/06-tcgen05.py` | 单线程发射 `tcgen05_mma`、`allocate_tensor_memory` 分配每 SM 256 KB 专用 TMEM、`tcgen05_commit` 与 TMEM 读回写回 |

### 模块 IV · Gluon Blackwell 极限优化（G07–G14）

综合运用持久调度、生产者-消费者 Warp 分工、非连续稀疏 TMA、直通 TMEM 拷贝、底层微缩放矩阵乘、硬件动态任务窃取、隐式卷积与跨 SM 2-CTA 协同，达到媲美甚至追平顶尖手写汇编库（cuBLAS / CUTLASS）的 Blackwell 极限吞吐。

| 编号 | 教程页面（点击阅读） | 上游源码路径 | 核心原语与关键技术 |
| :--- | :--- | :--- | :--- |
| **G07** | [G07 Gluon 持久内核调度](gluon-07-persistence/) | `python/tutorials/gluon/07-persistence.py` | 在 Gluon 中手写跨输出 Tile 无缝衔接的持久循环、Prologue/Epilogue 重叠与全芯片 SM 负载均衡 |
| **G08** | [G08 Warp Specialization 角色分离](gluon-08-warp-specialization/) | `python/tutorials/gluon/08-warp-specialization.py` | `gl.warp_specialize` 多角色分区、Producer/Consumer 异步环形队列双屏障与动态寄存器重配（`setmaxnreg`） |
| **G09** | [G09 TMA Gather / Scatter 非连续访存](gluon-09-tma-gather-scatter/) | `python/tutorials/gluon/09-tma-gather-scatter.py` | Blackwell 索引驱动行级 TMA Gather4/Scatter4 异步硬件指令，加速 Embedding 查表与 MoE Token 路由搬运 |
| **G10** | [G10 `tcgen05.cp`（SMEM 直通 TMEM）](gluon-10-tcgen05-copy/) | `python/tutorials/gluon/10-tcgen05-copy.py` | 绕过寄存器堆将共享内存张量或缩放因子直接异步搬入 TMEM 的专用数据通路与指令同步 |
| **G11** | [G11 `tcgen05.mma.scaled` 底层微缩放](gluon-11-tcgen05-mma-scaled/) | `python/tutorials/gluon/11-tcgen05-mma-scaled.py` | MXFP8/MXFP4/NVFP4 缩放因子 TMEM 布局、`tcgen05.cp` 协同装填与极速低比特 Blackwell GEMM 实战 |
| **G12** | [G12 Blackwell CLC 硬件动态调度](gluon-12-cluster-launch-control/) | `python/tutorials/gluon/12-cluster-launch-control.py` | Cluster Launch Control（`clc.try_cancel` / `load_result` / `is_canceled`）异步取消未发射 CTA 块并动态窃取工作，消除长尾 |
| **G13** | [G13 TMA Im2col 硬件隐式卷积](gluon-13-conv-im2col/) | `python/tutorials/gluon/13-conv-im2col.py` | 零显存膨胀的硬件级 5D TMA Im2col 描述符映射、卷积边界自动补零与 `tcgen05` 隐式 GEMM 融合 |
| **G14** | [G14 Blackwell 2-CTA / Multi-CTA 协同 GEMM](gluon-14-multicta/) | `python/tutorials/gluon/14-multicta.py` | Thread Block Cluster（CGA）、`cga_layout` / `LinearEncoding(block=...)`、TMA Multicast 广播、Distributed SMEM 与 2-CTA 协同矩阵乘 |

## 推荐阅读与实践建议

1. **循序渐进运行源码**：建议在配备 NVIDIA Ampere/Hopper/Blackwell GPU 或 AMD Instinct GPU 的环境中，从 [Tutorial 01](01-vector-add/) 开始逐篇运行脚本并观察 `triton.testing.perf_report` 生成的带宽（GB/s）或算力（TFLOPS）曲线。
2. **善用双版本对照**：源码精译版完整保留了每一行代码、注释与参数默认值，适合查表与直接复现；遇到不熟悉的硬件概念（如 L2 Swizzle 公式、Online Softmax 数学证明、Linear Layout 矩阵基、TMEM 列映射或 2-CTA `mbarrier` 协议）时，直接点击页眉「交互精学版」获取逐步推导与图解。
3. **配合编译器 IR 检视**：学习模块 III 与模块 IV 时，可在环境变量中设置 `MLIR_ENABLE_DUMP=1` 或调用 `kernel.asm["ttgir"]` / `kernel.asm["ptx"]`，将 Gluon 代码与实际生成的 TTGIR 及 PTX 指令一一对照验证。
