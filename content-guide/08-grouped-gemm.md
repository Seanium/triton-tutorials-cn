在现代大语言模型推理与训练系统中，**混合专家模型（Mixture-of-Experts, MoE，如 Mixtral、DeepSeek-V3、Qwen-MoE）**与**多适配器并发服务（Multi-LoRA，如 Punica、S-LoRA）**都会在同一层产生大量**形状互不相同、显存地址离散**的矩阵乘法任务。标准批量矩阵乘（`torch.bmm` / `cublasGemmStridedBatchedEx`）要求批次内所有矩阵拥有完全一致的 $(M, N, K)$ 与固定步长，对此无能为力；而用 Python `for` 循环逐一调用 `torch.matmul` 则会触发严重的性能悬崖。本精学指南从硬件执行模型出发，完整剖析 Triton **Grouped GEMM** 如何以**单核持久化 CTA 网格 + 设备端动态尺寸索引 + Hopper 设备端 TMA 描述符**彻底解决这一系统瓶颈。

## 1. 为什么顺序 `for` 循环调用 `torch.matmul` 会拖垮 GPU？

假设某一 MoE 层包含 $G$ 个路由专家，第 $g$ 个专家分配到 $M_g$ 个 Token（动态路由决定，各专家各不相同），需要计算 $C_g = A_g B_g$，其中 $A_g \in \mathbb{R}^{M_g \times K_g}$、$B_g \in \mathbb{R}^{K_g \times N_g}$。如果采用朴素实现：

```python
for a, b in zip(group_A, group_B):
    torch.matmul(a, b)
```

GPU 会在**前端发射路径**与**后端 SM 调度路径**上同时遭受双重性能损失。

### 1.1 瓶颈一：CPU 核函数启动延迟（Kernel Launch Overhead）

每次 `torch.matmul` 在主机端都会依次经过 Python 解释器分发、PyTorch ATen Dispatcher、cuBLASLt 启发式算法查找以及 CUDA Driver 命令队列（Pushbuffer）提交，单次启动延迟 $T_{\text{launch}}$ 通常为 $5\text{–}15\ \mu\text{s}$。

考虑典型解码阶段（Decode）或小批 MoE 场景：单专家 Token 数 $M_g \in [16, 128]$、隐藏维 $N = K = 4096$，在 H100（FP16 算力 $989\ \text{TFLOP/s}$）上，单个专家 GEMM 的纯 GPU 执行时间 $T_{\text{gpu}}(M_g, N, K)$ 往往仅 $4\text{–}10\ \mu\text{s}$。当 $T_{\text{gpu}} < T_{\text{launch}}$ 时，CPU 命令发射速度跟不上 GPU 消费速度，GPU 流多处理器在两个 Kernel 之间被迫空转（Launch Bubble）：

$$
T_{\text{seq}} = \sum_{g=0}^{G-1} \max\!\left(T_{\text{launch}},\ T_{\text{gpu}}(M_g, N_g, K_g)\right) + T_{\text{tail}}
$$

当 $G = 64$ 且每专家仅耗时 $5\ \mu\text{s}$ 时，若 $T_{\text{launch}} = 10\ \mu\text{s}$，超过 **50% 的端到端时间被纯主机端发射开销吞噬**。

### 1.2 瓶颈二：GPU SM 波次量化与利用率坍塌（Wave Quantization & Tail Effect）

即便借助 CUDA Graph 将 $T_{\text{launch}}$ 压缩至约 $1\text{–}2\ \mu\text{s}$，同一默认 CUDA Stream 上顺序发射 $G$ 个独立 GEMM Kernel 仍面临更本质的硬件瓶颈——**跨 Kernel 的栅栏同步与波次量化（Wave Quantization）**。

设 GPU 拥有 $S$ 个物理 SM，单个 SM 受限于寄存器与共享内存可同时驻留 $c$ 个 CTA，则 GPU 的**单波并发容量**为：

$$
W = c \cdot S
$$

对于第 $g$ 个矩阵乘，采用分块尺寸 $(B_M, B_N)$ 时，其输出矩阵共切分为：

$$
T_g = \left\lceil \frac{M_g}{B_M} \right\rceil \cdot \left\lceil \frac{N_g}{B_N} \right\rceil
$$

个输出 Tile（即独立 CTA 任务）。

- **顺序发射 $G$ 个独立 Kernel**：默认 Stream 要求前一个 Kernel 的所有 CTA 全部退场（Grid Drain）后才发射下一个 Kernel，因此总波次数为各问题波次之和：
  $$
  N_{\text{waves}}^{\text{seq}} = \sum_{g=0}^{G-1} \left\lceil \frac{T_g}{W} \right\rceil
  $$
- **单内核 Grouped GEMM 融合**：所有 $G$ 个问题的 Tile 被首尾拼接为总长 $T_{\text{total}} = \sum_{g=0}^{G-1} T_g$ 的统一任务空间，由同一批常驻 CTA 连续消费，总波次数骤降至：
  $$
  N_{\text{waves}}^{\text{grouped}} = \left\lceil \frac{\sum_{g=0}^{G-1} T_g}{W} \right\rceil
  $$

由于上取整函数 $\lceil \cdot \rceil$ 的严格次可加性，对应平均 SM 利用率对比为：

$$
\eta_{\text{seq}} = \frac{\sum_{g=0}^{G-1} T_g}{W \sum_{g=0}^{G-1} \lceil T_g / W \rceil}
\quad \ll \quad
\eta_{\text{grouped}} = \frac{\sum_{g=0}^{G-1} T_g}{W \left\lceil \left(\sum_{g=0}^{G-1} T_g\right) / W \right\rceil}
$$

例如在拥有 $S = 132$ 个 SM（$c = 1 \Rightarrow W = 132$）的 H100 上，计算 4 个 $512 \times 512$ 方阵乘法（$B_M = B_N = 128$），每个问题仅产生 $4 \times 4 = 16$ 个 Tile：
- 顺序发射 4 次 cuBLAS：每次仅激活 $16 / 132 = 12.1\%$ 的 SM，耗时 4 个严重不满的波次（外加 4 次 Launch 开销）。
- Grouped GEMM 单核融合：4 个问题的 $4 \times 16 = 64$ 个 Tile 一次性塞入 **1 个波次**并发执行，波次数直接下降 $4\times$，SM 并发度提升 $4\times$。

<div class="callout" markdown="1">
**为什么不能直接用多 CUDA Stream（Multi-Stream）并发执行多个 `torch.matmul` 来替代 Grouped GEMM？**

多 Stream 方案在实际生产中面临三重硬伤：① **同步与流管理开销**：需要 `cudaEventRecord` / `cudaStreamWaitEvent` 构成 Fork-Join 依赖图，在 $G$ 较大时同步开销显著；② **硬件并发队列上限**：NVIDIA GPU 的硬件 Hyper-Q（Work Queue）并发流数量上限通常为 32，超过后产生虚假序列化；③ **无跨问题负载均衡与元数据局部性**：不同 Stream 的 cuBLAS 内核可能选出寄存器/SMEM 占用不同的微内核，导致同 SM 无法混排（Occupancy Fragmentation），且每次仍需独立完成 Prologue 与 Epilogue 调度。因此，单核融合的 Grouped GEMM 是 MoE/Multi-LoRA 的唯一高吞吐解法。
</div>

---

## 2. 持久单内核动态 Tile 循环深度解剖

理解 `grouped_matmul_kernel` 的关键在于厘清其**两层调度语义**：

- **问题尺寸维度是设备端动态的（Dynamic On-Device Problem Sizing）**：主机端不需要预先在 CPU 上扫描各矩阵大小、计算前缀和或构建巨大的 `tile_id -> (g, tile_m, tile_n)` 查表数组；每个问题的 $(M_g, N_g, K_g)$ 存放在设备张量 `group_gemm_sizes` 中，由 CTA 在运行时读取并即时推算每个问题的分块数 `num_tiles`。
- **CTA 到 Tile 的分配策略是静态步进轮询（Static Strided Round-Robin）**：整个 Kernel 仅启动固定数量 `NUM_SM` 个持久化 CTA（`grid = (NUM_SM,)`），第 $p$ 号 CTA（`tile_idx = tl.program_id(0)`）只负责处理全局编号满足 $\text{tile\_idx} \equiv p \pmod{\text{NUM\_SM}}$ 的所有 Tile，无需全局原子锁（`atomicAdd`）。

### 2.1 核心状态机逐行追踪

```python
tile_idx = tl.program_id(0)
last_problem_end = 0
for g in range(group_size):
    gm = tl.load(group_gemm_sizes + g * 3)
    gn = tl.load(group_gemm_sizes + g * 3 + 1)
    gk = tl.load(group_gemm_sizes + g * 3 + 2)
    num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
    num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
    num_tiles = num_m_tiles * num_n_tiles
    while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
        ...
        tile_idx_in_gemm = tile_idx - last_problem_end
        tile_m_idx = tile_idx_in_gemm // num_n_tiles
        tile_n_idx = tile_idx_in_gemm % num_n_tiles
        ...  # 执行该 Tile 的 K 维主循环与结果写回
        tile_idx += NUM_SM
    last_problem_end = last_problem_end + num_tiles
```

将所有 $G$ 个问题的 Tile 逻辑上拼接为一条连续的一维数轴，定义问题 $g$ 的全局 Tile 区间为 $[L_g, R_g)$，其中：

$$
L_0 = 0, \qquad R_g = L_g + T_g, \qquad L_{g+1} = R_g
$$

随着外层循环变量 $g$ 从 $0$ 单调递增到 $G - 1$，每个 CTA 持有的游标 `tile_idx` 与问题区间 $[L_g, R_g)$ 存在三种相对位置关系：

1. **`tile_idx >= R_g`（尚未追上）**：当前 CTA 下一个要算的 Tile 落在后续某个更靠后的问题中，直接跳过 `while` 循环，将 `last_problem_end` 推进至 $R_g$。跳过单问题的代价仅是 3 次命中 L1/L2 Cache 的 `int32` 加载和 2 次整数除法。
2. **`L_g <= tile_idx < R_g`（命中区间）**：进入 `while` 循环，计算局部线性编号 `tile_idx_in_gemm = tile_idx - L_g`，解码出二维坐标 $(m, n)$，完成整个 $K_g$ 维矩阵乘并写回全局显存，随后推进 `tile_idx += NUM_SM`。若问题 $g$ 很大（$T_g > \text{NUM\_SM}$），该 CTA 会在同一 `while` 内连续处理问题 $g$ 的多个 Tile；一旦 `tile_idx >= R_g`，立刻退出 `while` 并自然滑入下一个问题 $g + 1$。
3. **`tile_idx < L_g`**：由于每次命中都会把 `tile_idx` 推进到 $\ge R_g$，且初始 `tile_idx >= 0 = L_0`，**循环不变量 `tile_idx >= last_problem_end` 在任意时刻恒成立**！（代码中保留 `tile_idx >= last_problem_end` 作为防御性区间检查。）

### 2.2 异构尺寸 Tile 在 SM 间的调度时间线（ASCII 图解）

取官方测试案例中的 4 组异构方阵 $M_g = N_g = K_g \in \{1024, 512, 256, 128\}$，设分块 $B_M = B_N = 128$：

| 问题 $g$ | 形状 $(M_g, N_g, K_g)$ | 分块网格 $(M_{\text{tiles}} \times N_{\text{tiles}})$ | Tile 数 $T_g$ | 全局 Tile 区间 $[L_g, R_g)$ |
| :---: | :---: | :---: | :---: | :---: |
| P0 | $1024 \times 1024 \times 1024$ | $8 \times 8$ | 64 | $[0,\ 64)$ |
| P1 | $512 \times 512 \times 512$ | $4 \times 4$ | 16 | $[64,\ 80)$ |
| P2 | $256 \times 256 \times 256$ | $2 \times 2$ | 4 | $[80,\ 84)$ |
| P3 | $128 \times 128 \times 128$ | $1 \times 1$ | 1 | $[84,\ 85)$ |

在配置 `NUM_SM = 84`（如 A100/RTX 4090 级虚拟 SM 数）下，对比顺序 cuBLAS 与 Triton Persistent Grouped GEMM 的 SM 占用时间线：

```text
【方式 A：顺序 4 次 cuBLAS / torch.matmul（4 次 Launch + 4 个独立波次）】
SM 0..15  : [Launch][==== P0 (64 tiles) ====][Launch][== P1 (16) ==][Launch][P2][Launch][P3]
SM 16..63 : [Launch][==== P0 (64 tiles) ====][Launch][--- IDLE ---][Launch][--][Launch][--]
SM 64..83 : [Launch][------- IDLE ----------][Launch][--- IDLE ---][Launch][--][Launch][--]
            ^       ^                        ^                     ^           ^
            Gap 1   仅 64/84 SM 活跃          Gap 2 (16/84 SM)      Gap 3 (4)   Gap 4 (1)

【方式 B：Triton Grouped GEMM（1 次 Launch，NUM_SM = 84 持久化网格）】
            全局 Tile 空间拼接: [0..63: P0] [64..79: P1] [80..83: P2] [84: P3]
SM 0      : [Launch][==== P0 tile 0  (K=1024) ====][P3 tile 84 (K=128)]  <-- tile_idx: 0 -> 84
SM 1..63  : [Launch][==== P0 tile 1..63 (K=1024) ====]                   <-- tile_idx: 1..63
SM 64..79 : [Launch][== P1 tile 64..79 (K=512) ==]                       <-- 零等待直接执行 P1!
SM 80..83 : [Launch][= P2 tile 80..83 (K=256) =]                         <-- 零等待直接执行 P2!
            ^
            仅 1 次 Launch！所有 84 个 SM 在第 1 波即 100% 饱和，P1/P2 完全隐藏在 P0 的执行阴影下！
```

这张时间线清晰揭示了一个容易被忽视的收益：**当同组问题的 $K_g$ 不同时，单核并发不仅消除了 Launch Gap 和波次碎片，还让较小 $K_g$ 的子问题（P1、P2）完全隐藏在大 $K_g$ 子问题（P0）的并行执行时间内**，使得 4 个 GEMM 的总耗时几乎等同于单个最大问题 P0 加上极短的 P3 尾块！

---

## 3. 设备端指针/维度表索引与内存工程陷阱

### 3.1 设备端元数据布局与二级指针解引用

由于 Triton/CUDA 核函数参数列表不能接收长度可变的 Python `list[Tensor]`，主机端 `group_gemm_fn` 将 5 类控制元数据打包为 5 个一维设备张量传入 GPU：

```text
Host Python Lists                       Device Metadata Tensors (HBM / L2 Cached)
──────────────────                      ──────────────────────────────────────────
[A_0.data_ptr(), ..., A_{G-1}]  ──H2D──▶ d_a_ptrs  [int64 × G]  ──┐
[B_0.data_ptr(), ..., B_{G-1}]  ──H2D──▶ d_b_ptrs  [int64 × G]  ──┼─▶ 指向离散分布的 HBM 矩阵：
[C_0.data_ptr(), ..., C_{G-1}]  ──H2D──▶ d_c_ptrs  [int64 × G]  ──┘   A_0 (M0×K0), A_1 (M1×K1)...
                                                                       B_0 (K0×N0), B_1 (K1×N1)...
[M_0, N_0, K_0, M_1, N_1, ...]  ──H2D──▶ d_g_sizes [int32 × 3G]        C_0 (M0×N0), C_1 (M1×N1)...
[lda_0, ldb_0, ldc_0, ...]      ──H2D──▶ d_g_lds   [int32 × 3G]
```

在内核内部，完成二级指针解引用的关键语句是：

```python
a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(tl.float16))
```

在底层 LLVM IR / PTX 中，该操作分为两步：
1. `tl.load(group_a_ptrs + g)` 从全局显存（经 L1/L2 只读缓存高度复用）读取一个 64 位无符号整数，即矩阵 $A_g$ 在 HBM 中的虚拟首地址。
2. `.to(tl.pointer_type(tl.float16))` 执行零指令开销的 `inttoptr` 类型转换，使 `a_ptr` 成为合法的 `fp16*` 标量基址，供后续 `a_ptr + offs_am[:, None] * lda + offs_k[None, :]` 生成 64 位全局内存地址向量。

紧接着在 $K$ 维内循环中，源码显式插入了两条对齐提示：

```python
tl.multiple_of(a_ptrs, [16, 16])
tl.multiple_of(b_ptrs, [16, 16])
```

**为什么这两行 `tl.multiple_of` 至关重要？**
因为 `a_ptr` 是从设备张量动态加载的运行时指针，`lda`、`ldb` 也是从 `g_lds` 动态加载的运行时标量，编译器在静态分析阶段完全无法推断 `a_ptrs` 与 `b_ptrs` 是否满足 16 字节对齐。若缺少 `tl.multiple_of(..., [16, 16])`，Triton 后端将保守退化为逐元素 16-bit 标量加载（`ld.global.u16`），不仅丧失 128-bit 向量化合并访存（`ld.global.v4.b32` / Ampere `cp.async.cg.shared.global` 16B），还会直接阻断 `cp.async` 多级软件流水线！提供 `[16, 16]` 对齐提示后（FP16 下 16 元素 = 32 字节，满足 16B 对齐要求），编译器即可安全发射全宽异步流水线拷贝。

### 3.2 教学源码中的三个真实生产陷阱（Production Gotchas）

<div class="callout" markdown="1">
**工程落地必查清单：从官方教程到生产级 MoE 内核必须修复的三处隐藏陷阱**

1. **陷阱一：5 次小张量 H2D 拷贝开销（`group_gemm_fn` vs `triton_perf_fn`）**
   `group_gemm_fn` 每次调用都在 Python 中构造 5 个列表并连续执行 5 次 `torch.tensor(..., device=DEVICE)`，触发 5 次独立的 PCIe H2D 小拷贝，总耗时高达 $50\text{–}100\ \mu\text{s}$——远超小矩阵分组 GEMM 本身的 $15\ \mu\text{s}$！这正是官方基准代码特意抽出 `triton_perf_fn` 的原因。在真实 MoE 推理引擎（如 vLLM、SGLang、DeepSeek-V3）中，路由重排（Token Permute）核函数会直接在 GPU 显存中生成 `expert_offsets`（或 `group_gemm_sizes`），**全程零 H2D 拷贝**；若必须由 CPU 传入指针表，也应合并为单个 Pinned Memory 缓冲区并通过单次 `non_blocking=True` 异步拷贝完成。
2. **陷阱二：未加边界掩码的完整分块假设（`# assume full tile for now`）**
   基础版 `grouped_matmul_kernel` 的 `tl.load(a_ptrs)`、`tl.load(b_ptrs)` 与 `tl.store(c_ptrs, c)` 均省略了 `mask` 与 `other=0.0`。一旦 MoE 某专家路由到的 Token 数 $M_g$ 不是 `BLOCK_SIZE_M` 的整数倍（例如 $M_g = 37$），内核将发生**越界读脏数据（污染累加器）以及越界写踩踏相邻张量显存**！生产环境必须补全二维边界掩码（见自测题 3），或在 TMA 路径下满足 16 字节内维步长对齐。
3. **陷阱三：`@triton.autotune(key=['group_size'])` 的缓存键碰撞**
   因为 $(M_g, N_g, K_g)$ 存放在设备张量中，Triton Autotuner 在主机端看不到矩阵具体形状，只能用 `group_size` 作为唯一缓存键。当同一进程先后运行两组同样满足 `group_size=4` 但尺寸天差地别的工作负载（例如先跑 $128 \times 128$ 方阵、再跑 $1024 \times 8192 \times 8192$ 大矩阵）时，后者会直接复用前者缓存的次优配置！工业实践中应额外传入一个启发式分桶键（如 `avg_m_bucket`、`n_bucket`）参与 `key` 哈希。
</div>

---

## 4. Hopper TMA 加速变体与设备端描述符更新

在 NVIDIA Hopper（SM90）及 Blackwell（SM100）架构上，硬件引入了 **TMA（Tensor Memory Accelerator）**——专用异步多维张量搬运引擎。然而在常规单矩阵 GEMM（Tutorial 09）中，TMA 描述符（`CUtensorMap`，128 字节结构体）由主机端提前创建并通过核函数常量内存（`__grid_constant__`）传入；在 Grouped GEMM 中，组内矩阵数量可变、指针和尺寸均驻留设备端，主机端常量参数方案不再适用。

`grouped_matmul_tma_kernel` 展示了 Triton 如何利用 **设备端动态 TMA 描述符（On-Device Tensor Descriptor Creation）** 解决这一难题。

### 4.1 全局临时显存分配器与 PTX 描述符生命周期

```python
def alloc_fn(size: int, alignment: int, stream: Optional[int]):
    return torch.empty(size, device="cuda", dtype=torch.int8)

triton.set_allocator(alloc_fn)
```

在底层硬件上，TMA 引擎只能从**全局显存（Global Memory）**中读取 64 字节对齐的 128 字节 `CUtensorMap` 对象。当 Triton 编译器在内核内遇到 `tl.make_tensor_descriptor(...)` 时：
1. 运行时通过用户注册的 `alloc_fn` 预分配一块设备端全局 Scratchpad 缓冲区，按每个 CTA 独占槽位（Per-CTA Slot）划分，避免跨 CTA 竞争。
2. 当 CTA 调用 `tl.make_tensor_descriptor(a_ptr, shape=[gm, gk], strides=[lda, 1], block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K])` 时，内核在设备端通过 PTX `tensormap.replace` 指令将动态的 `a_ptr`、`gm`、`gk`、`lda` 写入该 CTA 专属的全局显存 `CUtensorMap` 槽位，并自动插入 `fence.proxy.tensormap::generic` 内存屏障，确保 TMA 异步代理单元能立刻看到最新描述符。
3. 随后 `a_desc.load([offs_am, kk * BLOCK_SIZE_K])` 直接发射单线程硬件 TMA 异步拷贝指令（`cp.async.bulk.tensor.2d.shared::cluster.global`），由硬件自动完成多维地址生成、SMEM Swizzle 排布与**越界自动补零（Hardware OOB Zero-Fill）**；写回阶段 `c_desc.store([offs_cm, offs_cn], c)` 亦由硬件自动屏蔽越界写入，彻底消除了基础版中手写越界 Mask 的寄存器与分支开销！

### 4.2 关键优化：将描述符构造外提至 `while` 循环之外

对比基础版与 TMA 版内层结构可以发现一处极其精巧的差异：

- 基础版 `grouped_matmul_kernel`：直接在 `for g` 下写 `while (...)`，每处理一个 Tile 都重复加载 `lda, ldb, ldc, a_ptr, b_ptr, c_ptr`。
- TMA 版 `grouped_matmul_tma_kernel`：在 `while` 外层增加了一层**守卫条件（Guard `if`）**：

```python
if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
    lda = tl.load(g_lds + g * 3)
    ...
    a_desc = tl.make_tensor_descriptor(...)
    b_desc = tl.make_tensor_descriptor(...)
    c_desc = tl.make_tensor_descriptor(...)

    while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
        ...
        tile_idx += NUM_SM
```

由于 `tensormap.replace` + `fence.proxy.tensormap` 存在数十至上百个周期的全局代理同步开销，将其外提至 `if` 分支内后，**每个 CTA 对单个子问题 $g$ 最多只需构造一次 `a_desc / b_desc / c_desc`**；若该 CTA 在问题 $g$ 上连续负责 $m$ 个 Tile（$m = \lceil T_g / \text{NUM\_SM} \rceil$），描述符更新开销即被均摊为 $1/m$；若该 CTA 完全不参与问题 $g$，则连 1 次构造也不触发。

### 4.3 为什么 TMA 版要求输入 $B$ 转置为 `(N, K)` 并计算 `tl.dot(a, b.T)`？

观察 `group_gemm_tma_fn` 第 341–343 行：

```python
assert A.shape[1] == B.shape[1]
M, K = A.shape
N, K = B.shape
```

与基础版 `A: (M, K), B: (K, N)` 不同，TMA 版要求将 $B$ 预先转置并连续化为 `B_T = B.T.contiguous()`（形状 `(N, K)`，步长 `[ldb, 1]`），并在内循环执行 `accumulator += tl.dot(a, b.T)`。背后有两条硬核硬件约束：

1. **Hopper WGMMA 的操作数主序约束（尤其是 FP8）**：Hopper 的第四代张量核指令 `wgmma.mma_async` 对 **FP8（`tl.float8e4nv` / `e4m3`）** 矩阵乘强制要求两个输入矩阵在共享内存中均为 **$K$-主序（K-Major，即 TN 布局：$A$ 为行主序 $M \times K$，$B$ 为列主序 $K \times N$，等价于行主序存储的 $B^T \in \mathbb{R}^{N \times K}$）**。只有满足此布局，硬件才能零转置地将 SMEM Swizzle 块直接馈入 WGMMA 阵列。
2. **TMA 硬件内维 16 字节连续对齐要求**：TMA 2D 拷贝要求最内维（步长为 1 的维度）连续且行步长 `stride(0)` 对齐至 16 字节。令 $A$ 和 $B^T$ 的内维均为 $K$，使两者均能以最大带宽沿 $K$ 维连续加载 `BLOCK_SIZE_K`（64 或 128 元素，对应 FP16 下 128B/256B 或 FP8 下 64B/128B，完美匹配 128B Cache Line 与 SMEM Swizzle 粒度）。

<div class="callout" markdown="1">
**TMA 调优空间 `tma_configs` 背后的 SMEM 容量账本**

`tma_configs` 固定 `BM = 128`，搜索 `BN ∈ {128, 256}`、`BK ∈ {64, 128}`、`num_stages ∈ {3, 4}`、`num_warps ∈ {4, 8}`。以 FP16 下最大配置 `(BM=128, BN=256, BK=64, num_stages=4)` 核算单 CTA 共享内存占用：
- 每级流水线操作数大小：$(128 \times 64 + 256 \times 64) \times 2\ \text{B} = 48\ \text{KB}$。
- 4 级流水线总 SMEM：$4 \times 48\ \text{KB} = 192\ \text{KB} < 228\ \text{KB}$（H100 单 SM 最大共享内存上限），同时 `num_warps = 8` 恰好构成 **2 个 Hopper Warpgroup（每组 4 Warps = 128 线程）**，协同发射大尺寸 WGMMA 充分喂饱张量核。
</div>

---

## 5. 官方基准测试曲线深度解读与硬件归因

结合官方源码中的两组 `@triton.testing.perf_report` 基准测试图表，我们从硬件执行特征逐点剖析每一处曲线走势与拐点。

### 5.1 基准一：4 组方阵乘法（`benchmark_square_matrices`）

![官方基准图 1：4 组 $N \times N$ FP16 方阵分组矩阵乘运行时间对比（纵轴 runtime(ms)，越低越快）。](/assets/images/sphx_glr_08-grouped-gemm_001.png)

观察图中两条曲线（横轴 $N \in \{128, 256, 512, 1024\}$，纵轴 `runtime(ms)`）：

- **$N = 128 \to 512$（中小矩阵区间）**：cuBLAS 顺序执行耗时从约 `0.0226 ms` 缓升至 `0.0329 ms`，而 Triton Grouped GEMM 仅为 `0.0124 ms` 至 `0.0175 ms`，稳定取得 **$1.8\times\text{–}1.9\times$ 加速**。
  - **硬件归因**：$N = 128$ 时，每个矩阵乘仅 $1\text{–}4$ 个 Tile，计算量仅 $2 \times 128^3 \approx 4.2\ \text{MFLOPs}$（GPU 纯计算不足 $1\ \mu\text{s}$），cuBLAS 曲线的 `0.0226 ms` 几乎完全由 **4 次核函数启动与命令流间同步延迟**主导；而 $N = 512$ 时，单问题 $16$ 个 Tile 远不足以填满 GPU，cuBLAS 受限于 4 波低利用率，Triton 通过单核发射合并 64 个 Tile 一次打满 SM。
- **$N = 1024$（中大型矩阵）**：cuBLAS 约 `0.0740 ms`，Triton 约 `0.0604 ms`（仍快约 **$1.22\times$**）。此时单个问题已有 $64$ 个 $128 \times 128$ Tile，计算时间占比上升，Launch 开销相对摊薄，但单核消除的跨问题尾部波次碎片（Tail Effect）依然带来超过 20% 的净收益。

### 5.2 基准二：大权重窄批处理（`benchmark_batches`，固定 $N = 8192, K = 8192$）

![官方基准图 2：4 组 $M \times 8192 \times 8192$ FP16 分组矩阵乘随 $M$ 变化的运行时间对比（纵轴 runtime(ms)，越低越快）。](/assets/images/sphx_glr_08-grouped-gemm_002.png)

这张图极具系统教学价值，呈现了三个截然不同的物理区间（类似 MoE 中专家权重 $8192 \times 8192$、每专家路由 $M$ 个 Token 的场景）：

1. **$M = 128, 256$**：cuBLAS（`0.45 ms` / `0.73 ms`）与 Triton（`0.44 ms` / `0.74 ms`）几乎持平。因为当 $M = 128, N = 8192$ 时，单个问题的 Tile 数已达 $1 \times 64 = 64$（采用 $128 \times 128$ 分块），且 $K = 8192$ 使单 Tile 耗时较长，Launch 延迟已被完全隐藏，双方均处于受权重矩阵 $B$ 访存带宽制约的 Memory-Bound 区间。
2. **$M = 512$ 的剧烈跃升拐点（cuBLAS `2.13 ms` vs Triton `1.48 ms`，Triton 快 $1.44\times$）**：
   - **硬件归因**：当 $M = 512, N = 8192$ 时，采用 $128 \times 128$ 分块，单个 GEMM 产生 $4 \times 64 = 256$ 个 Tile。在 108 SM（A100）或 84/128 级并发 GPU 上，单个 GEMM 的 $256$ 个 Tile 跨越了整数波次边界（例如 $256 / 108 = 2.37 \Rightarrow$ **3 波**，第 3 波仅激活 40 个 SM，高达 63% 的 SM 处于尾部空转！），同时 cuBLASLt 启发式策略在 $M = 512$ 处切换至更重计算分块，导致 4 个独立 GEMM 累加了 4 次尾部浪费（共 $4 \times 3 = 12$ 波）。而 Triton Grouped GEMM 将 $4 \times 256 = 1024$ 个 Tile 拼在一起连续调度（$1024 / 108 = 9.48 \Rightarrow$ 仅 **10 波**，甚至在 `NUM_SM = 128` 下恰好整除为 **8 个满波**！），耗时保持完美的线性增长。
3. **$M = 1024$ 时 cuBLAS 反超（`2.64 ms` vs Triton `2.87 ms`）**：
   - **硬件归因**：当 $M = 1024$ 时，单个 GEMM 已有 $8 \times 64 = 512$ 个 Tile，计算彻底进入 Compute-Bound 与 L2 缓存带宽敏感区。回顾基础版 `grouped_matmul_kernel` 第 136–137 行：
     ```python
     tile_m_idx = tile_idx_in_gemm // num_n_tiles
     tile_n_idx = tile_idx_in_gemm % num_n_tiles
     ```
     它使用的是**朴素行优先（Row-Major）Tile 映射**，完全没有应用 Tutorial 03 中的 **`GROUP_SIZE_M` L2 Cache Swizzling**！由于 `num_n_tiles = 64` 很大，同一时间并发的 84–128 个 CTA 沿同一行扫过整个 $8192$ 宽的权重矩阵 $B$，导致 $B$ 的列块在 L2 Cache 中发生严重颠簸（Thrashing），而 cuBLAS 内置了精细的 L2 光栅化（Rasterization）与手工微调的汇编 Epilogue，因此在大矩阵区反超未做 Swizzle 的基础版 Triton。在自测题 3 中，我们将直接用 8 行 Triton 代码补齐 L2 Swizzling 解决这一差距。

---

## 6. 工业级对比：CUTLASS Grouped GEMM vs Triton Grouped GEMM

在实际 LLM 推理框架（TensorRT-LLM、vLLM、SGLang、DeepSeek DeepGEMM）中，**NVIDIA CUTLASS Grouped GEMM** 与 **Triton Grouped GEMM** 是最主流的两条技术路线。下表从 8 个核心系统维度进行深度对比：

| 对比维度 | CUTLASS Grouped GEMM（2.x / 3.x SM90+） | Triton Grouped GEMM（本教程及工业扩展） |
| :--- | :--- | :--- |
| **编程抽象与代码量** | C++ 模板元编程（`GemmGrouped` / SM90 `GemmUniversalAdapter` + `GroupProblemShape`），核心模板实例化与绑定常需 500–2000 行 C++ | 纯 Python `@triton.jit` 块级编程，核心调度 + 计算内核仅 ~60–100 行代码 |
| **问题调度策略** | 持久化 CTA 循环；支持**二分查找**或线性推进定位问题边界；SM90 结合 Warp-Specialized Persistent Tile Scheduler 异步预取下一问题元数据 | 持久化 CTA 固定步长轮询（`tile_idx += NUM_SM`），线性扫描 `for g in range(group_size)`；可在 Triton 中按需改写为二分查找或原子计数 |
| **设备端 TMA 描述符更新** | 专用 DMA Warp 使用 SMEM 暂存模板 + `tensormap.replace` 更新并由硬件管理多缓冲描述符环，零阻塞计算 Warpgroup | 通过 `triton.set_allocator` + `tl.make_tensor_descriptor` 自动生成 GMEM 槽位更新与代理屏障，开发门槛极低 |
| **L2 Cache 局部性（Swizzling）** | 内置可配置 Threadblock Swizzle / L2 Rasterization（Along-M / Along-N），大矩阵下 L2 命中率极高 | 官方基础教程默认行优先（导致 $M=1024$ 处略输 cuBLAS），需手动加入 `GROUP_SIZE_M` 二维 Swizzle 映射 |
| **Tensor Core 与流水线极限** | 手工极致编排的 Hopper WGMMA + Producer/Consumer Warp Specialization + 寄存器重配（`setmaxnreg`）+ Ping-Pong 调度，逼近硬件 95%+ 峰值 | 依赖 Triton 编译器自动生成软件流水线与 TMA/WGMMA；常规场景可达 CUTLASS 85%–95%，极致 Hopper/Blackwell 场景需借助 Gluon 方言 |
| **越界处理与任意形状** | 原生 Predicated Load/Store 或 TMA 硬件越界处理，完美支持任意不规则 MoE Token 数 $M_g$ | 基础版教程假设完整分块（需手工补 `mask`）；TMA 版借助硬件自动补零（但仍需内维步长 16B 对齐） |
| **Epilogue 算子融合灵活性** | 需编写复杂的 EVT（Epilogue Visitor Tree）C++ 模板树，开发与编译调试成本极高 | **压倒性优势**：在 `tl.store` 前直接加 3–5 行 Python 即可融合 SwiGLU、GeLU、MoE Router 门控加权或动态 FP8 量化 Scale |
| **编译耗时与生态适用性** | C++ 模板膨胀导致编译极慢（数分钟至数十分钟），适合固定标准算子库（如 TensorRT-LLM / vLLM 预编译 Wheel） | JIT 秒级编译，极其适合快速迭代新型 MoE 激活融合、自定义量化分组（如 MXFP4/FP8）与 Multi-LoRA 研究 |

> **延伸架构提示（Contiguous MoE Grouped GEMM vs Pointer-Array Grouped GEMM）**：本教程展示的是最通用的**指针数组型（Pointer-Array）Grouped GEMM**，允许每个子问题 $(M_g, N_g, K_g)$ 三维全异且显存完全不连续。在现代 MoE 层中，所有专家的 $N, K$ 相同且激活张量经过 Token Permute 后常在显存中拼成一个大连续矩阵 $A \in \mathbb{R}^{M_{\text{total}} \times K}$（配合 `expert_offsets` 索引），权重打包为 3D 张量 $W \in \mathbb{R}^{E \times K \times N}$。此时只需 1 个偏移数组即可替代 `d_a_ptrs / d_b_ptrs / d_c_ptrs / d_g_lds`，并在设备端直接算出各专家起始地址，进一步降低元数据访存开销。

---

## 7. 深度学习工程实战自测（推导与计算）

{% details 自测题 1：MoE 路由 Token 分布 → Grouped GEMM 尺寸建模与波次量化（Wave Quantization）精确计算 %}

**题目背景**
某 Mixtral 风格 MoE 层部署在单卡 **NVIDIA H100 SXM（$S = 132$ 个 SM，设单 SM 驻留 $c = 1$ 个 CTA，单波容量 $W = 132$）** 上，包含 $G = 8$ 个专家，每个专家的前馈投影权重维度均为 $K = 4096, N = 4096$。某次推理 Batch 经 Top-2 Router 路由后，8 个专家实际收到的 Token 数高度倾斜：

$$
M = [45,\ 190,\ 12,\ 310,\ 88,\ 140,\ 260,\ 55]
$$

请计算并回答以下三个问题：
1. 若采用分块 $(B_M, B_N) = (128, 128)$，逐一计算各专家的 Tile 数 $T_g$；对比**顺序 8 次独立 GEMM**与**单内核 Grouped GEMM**的总波次数及平均 SM 利用率 $\eta$。
2. 计算上述 $(B_M, B_N) = (128, 128)$ 方案中，由于 $M_g$ 向上对齐至 $B_M$ 倍数而产生的**填充浪费率（Padding Waste Ratio）**。
3. 若将分块调整为 $(B_M, B_N) = (64, 128)$，重新计算总 Tile 数、波次数与填充浪费率，并分析为何小批量 MoE 场景中 `BLOCK_SIZE_M` 的选择存在"计算密度 vs 填充浪费"的权衡。

---

**完整推导与解答**

**1. $(B_M, B_N) = (128, 128)$ 下的波次与 SM 利用率对比**

在 $N = 4096$ 下，每个专家在 $N$ 方向上的分块数恒为：

$$
N_{\text{tiles}} = \left\lceil \frac{4096}{128} \right\rceil = 32
$$

逐专家计算 $M_{\text{tiles}, g} = \lceil M_g / 128 \rceil$、$T_g = M_{\text{tiles}, g} \times 32$ 及独立执行波次数 $\lceil T_g / 132 \rceil$：

| 专家 $g$ | Token 数 $M_g$ | $M_{\text{tiles}, g} = \lceil M_g / 128 \rceil$ | 输出 Tile 数 $T_g$ | 顺序执行波次 $\lceil T_g / 132 \rceil$ | 对齐后行数 $M_{\text{pad}, g}$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| E0 | 45 | 1 | 32 | 1 | 128 |
| E1 | 190 | 2 | 64 | 1 | 256 |
| E2 | 12 | 1 | 32 | 1 | 128 |
| E3 | 310 | 3 | 96 | 1 | 384 |
| E4 | 88 | 1 | 32 | 1 | 128 |
| E5 | 140 | 2 | 64 | 1 | 256 |
| E6 | 260 | 3 | 96 | 1 | 384 |
| E7 | 55 | 1 | 32 | 1 | 128 |
| **合计** | **1100** | **14** | **448** | **8 波** | **1792** |

- **顺序 8 次独立 GEMM**：
  - 总波次数：$N_{\text{waves}}^{\text{seq}} = 8$ 波（因为每个专家的 $T_g \le 96 < 132$，每次 Launch 均吃满 1 个不满波次）。
  - 平均 SM 利用率：
    $$
    \eta_{\text{seq}} = \frac{448}{8 \times 132} = \frac{448}{1056} \approx \mathbf{42.4\%}
    $$
    超过一半的 SM 算力在 8 次尾部空转中被白白浪费，且还需承受 8 次 Kernel Launch 延迟。
- **单内核 Grouped GEMM**：
  - 总 Tile 数：$T_{\text{total}} = 448$。
  - 总波次数：
    $$
    N_{\text{waves}}^{\text{grouped}} = \left\lceil \frac{448}{132} \right\rceil = \lceil 3.394 \rceil = \mathbf{4\ \text{波}}
    $$
  - 平均 SM 利用率：
    $$
    \eta_{\text{grouped}} = \frac{448}{4 \times 132} = \frac{448}{528} \approx \mathbf{84.8\%}
    $$
  - 仅消除波次量化一项，理论有效吞吐即实现 **$8 / 4 = 2.0\times$** 翻倍！

**2. $(B_M, B_N) = (128, 128)$ 的填充浪费率**

实际有效 Token 总数为 $\sum M_g = 1100$，而 Tensor Core 实际执行的完整分块等效行数为 $\sum M_{\text{pad}, g} = 14 \times 128 = 1792$，因此填充浪费的无效算力占比为：

$$
\text{Waste}_{128} = 1 - \frac{1100}{1792} = \frac{692}{1792} \approx \mathbf{38.6\%}
$$

**3. 切换为 $(B_M, B_N) = (64, 128)$ 后的重算与权衡**

各专家 $M_{\text{tiles}, g} = \lceil M_g / 64 \rceil$ 分别为：$[1, 3, 1, 5, 2, 3, 5, 1]$，合计 $\sum M_{\text{tiles}, g} = 21$，等效总行数 $21 \times 64 = 1344$：
- 填充浪费率骤降至：
  $$
  \text{Waste}_{64} = 1 - \frac{1100}{1344} = \frac{244}{1344} \approx \mathbf{18.2\%}
  $$
  （无效 FLOPs 减少一半以上！）
- 总 Tile 数：$21 \times 32 = 672$。注意由于每个 $64 \times 128$ Tile 的计算量恰好是 $128 \times 128$ 的一半，单波时长更短；此时波次数为 $\lceil 672 / 132 \rceil = \mathbf{6\ \text{波}}$（且 SM 利用率 $\eta = 672 / (6 \times 132) = \mathbf{84.8\%}$）。
- **有效耗时对比**（忽略访存差异，按单位 $64 \times 128$ Tile 耗时 $\tau$、$128 \times 128$ 耗时 $2\tau$ 估算）：
  - $B_M = 128$ 方案：$4\ \text{波} \times 2\tau = 8\tau$；
  - $B_M = 64$ 方案：$6\ \text{波} \times \tau = 6\tau$，反而快 **$25\%$**！
- **工程权衡结论**：减小 $B_M$ 会降低权重矩阵 $B$ 在寄存器/SMEM 内的复用率（算术强度 $\text{AI} \propto \frac{B_M B_N}{B_M + B_N}$ 下降），但大幅压缩了 MoE 稀疏小专家的尾部填充浪费。因此在大规模 MoE 推理（如 DeepSeek-V3 / vLLM）中，常根据路由后的平均每专家 Token 数动态选择 $B_M \in \{16, 32, 64, 128\}$，甚至支持按专家粒度分组（小专家走 $B_M=16/32$，大专家走 $B_M=128$）。

{% enddetails %}

{% details 自测题 2：持久调度循环的跨问题边界追踪与 TMA 描述符构造次数精算 %}

**题目背景**
沿用官方正确性测试的 4 组异构方阵尺寸 `group_m = group_n = group_k = [1024, 512, 256, 128]`，取 `BLOCK_SIZE_M = 128, BLOCK_SIZE_N = 128`，假设本次启动的持久化网格大小为 `NUM_SM = 32`（即共启动 32 个 CTA，编号 `0..31`）。

1. 完整手推 **CTA 0**（`program_id(0) = 0`）和 **CTA 20**（`program_id(0) = 20`）在整个 Kernel 生命周期中依次执行的所有 `(g, tile_idx, tile_m_idx, tile_n_idx)` 四元组轨迹。
2. 分别统计在 `grouped_matmul_tma_kernel` 中，CTA 0 与 CTA 20 各自调用了多少次 `tl.make_tensor_descriptor`（每次命中构造 `a_desc, b_desc, c_desc` 计 3 次）？而在基础版 `grouped_matmul_kernel` 中，它们各自加载了多少次 `a_ptr / b_ptr / c_ptr`？
3. 给出任意 CTA $p \in [0, \text{NUM\_SM})$ 对问题 $g$（区间 $[L_g, R_g)$）**恰好构造 0 次 TMA 描述符**的充要数学条件。

---

**完整推导与解答**

首先明确 4 个问题的全局 Tile 区间与局部行宽 `num_n_tiles`：
- $g = 0$（$1024 \times 1024$）：`num_m_tiles = 8, num_n_tiles = 8, num_tiles = 64`，区间 $[0, 64)$。
- $g = 1$（$512 \times 512$）：`num_m_tiles = 4, num_n_tiles = 4, num_tiles = 16`，区间 $[64, 80)$。
- $g = 2$（$256 \times 256$）：`num_m_tiles = 2, num_n_tiles = 2, num_tiles = 4`，区间 $[80, 84)$。
- $g = 3$（$128 \times 128$）：`num_m_tiles = 1, num_n_tiles = 1, num_tiles = 1`，区间 $[84, 85)$。

总 Tile 数 $T_{\text{total}} = 85$，步长 `NUM_SM = 32`。

**1. CTA 0 与 CTA 20 的完整执行轨迹**

- **CTA 0**（访问全局序列 $0, 32, 64, 96\text{（越界结束）}$）：
  1. $g = 0$，区间 $[0, 64)$：
     - `tile_idx = 0`：局部编号 `0 - 0 = 0`，`tile_m_idx = 0 // 8 = 0`，`tile_n_idx = 0 % 8 = 0` $\Rightarrow$ **`(g=0, tile_idx=0, m=0, n=0)`**；推进 `tile_idx = 32`。
     - `tile_idx = 32`（仍在 $[0, 64)$ 内）：局部编号 `32`，`tile_m_idx = 32 // 8 = 4`，`tile_n_idx = 32 % 8 = 0` $\Rightarrow$ **`(g=0, tile_idx=32, m=4, n=0)`**；推进 `tile_idx = 64`。退出 `while`。
  2. $g = 1$，区间 $[64, 80)$：
     - `tile_idx = 64`：局部编号 `64 - 64 = 0`，`tile_m_idx = 0 // 4 = 0`，`tile_n_idx = 0 % 4 = 0` $\Rightarrow$ **`(g=1, tile_idx=64, m=0, n=0)`**；推进 `tile_idx = 96`。退出 `while`。
  3. $g = 2$（$[80, 84)$）与 $g = 3$（$[84, 85)$）：`tile_idx = 96 >= 84` 且 `>= 85`，直接跳过。

- **CTA 20**（访问全局序列 $20, 52, 84, 116\text{（越界结束）}$）：
  1. $g = 0$，区间 $[0, 64)$：
     - `tile_idx = 20`：局部编号 `20`，`m = 20 // 8 = 2, n = 20 % 8 = 4` $\Rightarrow$ **`(g=0, tile_idx=20, m=2, n=4)`**；推进 `tile_idx = 52`。
     - `tile_idx = 52`：局部编号 `52`，`m = 52 // 8 = 6, n = 52 % 8 = 4` $\Rightarrow$ **`(g=0, tile_idx=52, m=6, n=4)`**；推进 `tile_idx = 84`。退出 `while`。
  2. $g = 1$（$[64, 80)$）：`tile_idx = 84 >= 80`，**跳过整个问题 1**！
  3. $g = 2$（$[80, 84)$）：`tile_idx = 84 >= 84`，**跳过整个问题 2**！
  4. $g = 3$（$[84, 85)$）：
     - `tile_idx = 84`：局部编号 `84 - 84 = 0`，`m = 0, n = 0` $\Rightarrow$ **`(g=3, tile_idx=84, m=0, n=0)`**；推进 `tile_idx = 116`。退出 `while`。

**2. 描述符构造次数与指针加载次数对比**

- **CTA 0**（命中问题 $g \in \{0, 1\}$，共处理 3 个 Tile）：
  - `grouped_matmul_tma_kernel`：外提 `if` 仅在 $g = 0$ 和 $g = 1$ 处各触发 1 次，共调用 $2 \times 3 = \mathbf{6}$ 次 `tl.make_tensor_descriptor`（在 $g=0$ 的 2 个 Tile 间复用了同一组描述符）。
  - `grouped_matmul_kernel`：指针加载位于 `while` 内部，3 个 Tile 每次均加载 3 个指针，共 $3 \times 3 = \mathbf{9}$ 次指针加载。
- **CTA 20**（命中问题 $g \in \{0, 3\}$，跳过 $g = 1, 2$，共处理 3 个 Tile）：
  - `grouped_matmul_tma_kernel`：同样仅触发 2 次外提 `if`，共 $2 \times 3 = \mathbf{6}$ 次 `tl.make_tensor_descriptor`，对跳过的 $g=1, 2$ 零描述符开销。
  - `grouped_matmul_kernel`：共 $3 \times 3 = \mathbf{9}$ 次指针加载。

**3. 构造 0 次 TMA 描述符的充要条件**

CTA $p$ 覆盖的全局 Tile 集合为 $\{ p + k \cdot \text{NUM\_SM} \mid k \in \mathbb{Z}_{\ge 0} \}$。其在问题 $g$ 的区间 $[L_g, R_g)$ 内不命中任何 Tile（即构造 0 次描述符）当且仅当区间 $[L_g, R_g)$ 中不包含任何模 $\text{NUM\_SM}$ 余 $p$ 的整数。等价写成代数形式：

$$
\left\lceil \frac{L_g - p}{\text{NUM\_SM}} \right\rceil = \left\lceil \frac{R_g - p}{\text{NUM\_SM}} \right\rceil
$$

特别地，当问题规模小于并发 CTA 数（$T_g = R_g - L_g < \text{NUM\_SM}$）时，恰好有 $\text{NUM\_SM} - T_g$ 个 CTA 会自动跳过问题 $g$；而当 $T_g \ge \text{NUM\_SM}$ 时，所有 CTA 均至少命中 1 次并构造 1 组描述符。

{% enddetails %}

{% details 自测题 3：面向生产环境的三大升级——L2 Swizzling、任意尺寸边界掩码与异构 $K_g$ 负载均衡 %}

**题目背景**
官方教程中的基础版 `grouped_matmul_kernel` 在三个方面做了简化：① 局部 Tile 坐标采用朴素行优先映射（导致 `benchmark_batches` 在 $M=1024, N=K=8192$ 处落后 cuBLAS）；② 假设完整分块，未加边界掩码；③ 采用静态轮询 `tile_idx += NUM_SM`，在组内各问题 $K_g$ 差异极大时可能引发严重的 SM 尾延迟。

请分别给出这三项生产级改进的精确代码实现或调度策略与数学分析。

---

**完整工程改进方案**

**1. 补齐问题内 `GROUP_SIZE_M` L2 Cache Swizzling**

将第 136–137 行的朴素行优先解码替换为 Tutorial 03 的二维分组光栅化映射（令 `GROUP_SIZE_M: tl.constexpr = 8`）：

```python
tile_idx_in_gemm = tile_idx - last_problem_end
num_pid_in_group = GROUP_SIZE_M * num_n_tiles
group_id = tile_idx_in_gemm // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
tile_m_idx = first_pid_m + ((tile_idx_in_gemm % num_pid_in_group) % group_size_m)
tile_n_idx = (tile_idx_in_gemm % num_pid_in_group) // group_size_m
```

- **收益量化**：在 $M = 1024, N = 8192$（`num_m_tiles = 8, num_n_tiles = 64`）下，朴素行优先的 64 个并发 CTA 读取 1 行 $A$ + 64 列 $B$（共 65 个 K-strip 块，权重 $B$ 复用率为 $1\times$）；引入 `GROUP_SIZE_M = 8` 后，同批 64 个并发 CTA 聚集在 $8 \times 8$ 的方阵子块内，仅读取 8 行 $A$ + 8 列 $B$（共 16 个 K-strip 块），**L2 Cache 流量直降 $75\%$**，直接抹平甚至反超大矩阵场景下的 cuBLAS 性能差距。

**2. 补齐任意形状边界掩码（支持任意 MoE Token 数 $M_g$）**

在非 TMA 内核中，必须对 $A, B$ 的读取附加 `mask` 与 `other=0.0`，并对 $C$ 的写回附加 `mask`（同时注意：**一旦 $K_g$ 不是 16 的倍数，必须去掉或按运行时对齐条件审慎使用 `tl.multiple_of`**，防止生成非法越界向量化指令）：

```python
offs_am = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
offs_bn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
offs_k = tl.arange(0, BLOCK_SIZE_K)
a_ptrs = a_ptr + offs_am[:, None] * lda + offs_k[None, :]
b_ptrs = b_ptr + offs_k[:, None] * ldb + offs_bn[None, :]

accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
    k_remaining = k - kk * BLOCK_SIZE_K
    a_mask = (offs_am[:, None] < gm) & (offs_k[None, :] < k_remaining)
    b_mask = (offs_k[:, None] < k_remaining) & (offs_bn[None, :] < gn)
    a = tl.load(a_ptrs, mask=a_mask, other=0.0)
    b = tl.load(b_ptrs, mask=b_mask, other=0.0)
    accumulator += tl.dot(a, b)
    a_ptrs += BLOCK_SIZE_K
    b_ptrs += BLOCK_SIZE_K * ldb

c = accumulator.to(tl.float16)
offs_cm = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
offs_cn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
c_ptrs = c_ptr + ldc * offs_cm[:, None] + offs_cn[None, :]
c_mask = (offs_cm[:, None] < gm) & (offs_cn[None, :] < gn)
tl.store(c_ptrs, c, mask=c_mask)
```

> **TMA 路径的边界说明**：`grouped_matmul_tma_kernel` 无需手写上述 `mask`，TMA 硬件会自动对超出 `shape=[gm, gk]`、`[gn, gk]` 的区域补零并丢弃越界 Store；但硬件强制要求 `a_ptr / b_ptr / c_ptr` 基址以及最外维步长 `lda * sizeof(dtype)`、`ldb * sizeof(dtype)`、`ldc * sizeof(dtype)` 为 **16 字节的整数倍**（即 FP16 下 `K` 和 `N` 需为 8 的倍数，FP8 下需为 16 的倍数）。

**3. 异构 $K_g$ 导致的静态轮询长尾及缓解方案**

假设 $G = 2$，问题 0 有 $T_0 = 32$ 个 Tile 且 $K_0 = 16384$（极重），问题 1 有 $T_1 = 64$ 个 Tile 且 $K_1 = 512$（极轻），并发 `NUM_SM = 64`：
- 在静态轮询 `tile_idx += 64` 下：
  - CTA `0..31` 既拿到 1 个极重的 P0 Tile（$K = 16384$），推进 $+64$ 后在全局号 `64..95` **又拿到 1 个 P1 Tile（$K = 512$）**，总工作量 $16896$；
  - CTA `32..63` 仅拿到 1 个极轻的 P1 Tile（全局号 `32..63`，工作量 $512$），完成后立刻闲置，导致严重的负载均衡失调！
- **三种工业级缓解方案**：
  1. **长作业优先排序（Longest-K-First Sorting）**：在主机端按 $K_g$ 降序排列问题元数据，避免轻作业排在重作业之后成为重 CTA 的二次尾块，代价为零核内开销。
  2. **全局原子计数器动态工作窃取（Atomic Work-Stealing）**：将 `tile_idx += NUM_SM` 替换为设备端单一全局计数器 `tile_idx = tl.atomic_add(work_counter_ptr, 1)`，先干完轻 Tile 的 SM 立即窃取剩余重 Tile，彻底消除异构 $K_g$ 尾延迟（在每次 Tile 耗时 $> 2\ \mu\text{s}$ 时，一次 L2 原子加的数十纳秒开销可完全忽略）。
  3. **Blackwell 硬件 CLC 动态调度（Cluster Launch Control）**：在 SM100 架构上，使用硬件级异步工作取消指令（详见 Gluon 12 教程）实现零原子竞争的硬件动态负载均衡。

{% enddetails %}
