在深度学习系统中，Dropout 看似是一个微不足道的 $O(N)$ 逐元素（elementwise）算子，实则是大规模 Transformer 训练中的**显存容量黑洞**与**隐性带宽瓶颈**。本精学版从硬件访存与数值算法双重视角出发，系统拆解朴素 Dropout 的显存与带宽开销，深入剖析 `tl.rand(seed, offsets)` 底层 **Counter-Based Philox 4×32-10** 无状态并行伪随机数生成器的数学双射机制，推导大语言模型 Attention/FFN 模块的显存收益，并给出官方**按行种子二维跨步 Dropout 练习**的完整可运行 Triton 实现与工程自测题。

## 一、系统栈定位：为什么 Dropout 会拖垮大模型显存？

在 Triton 课程体系中，本课承接 Tutorial 01–02 的逐元素与片上融合思想，并为 Tutorial 06（FlashAttention）中的**片上即时 Dropout（On-the-fly Attention Dropout）**与大模型训练中的**激活检查点（Activation Checkpointing）**奠定底层原语基础。

传统框架实现 Dropout 时，前向传播必须生成一个与激活张量同形状的保留掩码 $M \in \{0, 1\}^{N}$ 并持久化到高带宽显存（HBM），以便反向传播计算 $\frac{\partial \mathcal{L}}{\partial x} = \frac{M}{1-p} \odot \frac{\partial \mathcal{L}}{\partial y}$。这会引发三大系统级瓶颈：

1. **激活显存暴涨（$1\text{ B/elem}$ 起步）**：在 PyTorch 中，即便用最小的 `torch.bool` / `torch.uint8` 存储掩码，每个元素仍占 **$1\text{ Byte}$**（而官方教程的基线代码用 `int32` 存储更是占 $4\text{ Bytes/elem}$）。对于采用 FP16 / BF16（$2\text{ Bytes/elem}$）存储的激活值，仅保存 Dropout 掩码就会额外增加 **50% 的激活显存占用**。即便手工做 1-bit 位打包（bit-packing），仍需 $0.125\text{ B/elem}$ 显存，且引入复杂的位运算与对齐开销。
2. **前后向 HBM 带宽双重浪费**：
   - **前向**：朴素实现不仅要读 `x`、写 `output`，还要把整张掩码矩阵写回 HBM（若像基线那样先用 `torch.rand` 生成再启动 `_dropout`，还会多出一整轮 `x_keep` 的写与读）。
   - **反向**：除了读上游梯度 `dy` 与写下游梯度 `dx`，还必须把巨型掩码矩阵从 HBM 再次读入 SM。
3. **全局有状态 RNG 破坏重计算确定性**：传统 GPU PRNG 依赖全局状态机（如维护全局递增的 Philox offset 或每线程状态数组）。当开启 `torch.utils.checkpoint` 进行梯度检查点重计算时，框架被迫在每个检查点边界快照并恢复完整的 GPU RNG 状态（`preserve_rng_state=True`），一旦前向与重计算之间的核函数发射顺序或算子切分粒度发生微调，前后掩码立即失配，导致梯度错误。

<div class="callout" markdown="1">
**核心工程洞见（以算代存，Compute-for-Memory Trade-off）**：现代 GPU（如 H100 / A100）的算存比极高（FP32/INT32 吞吐高达数十 TFLOPS/TOPS，而 HBM 带宽仅 2–3.35 TB/s）。Dropout 本身是严重的 **Memory-Bound** 算子，SM 内的整数 ALU 单元在等待 HBM 数据返回时大量空闲。利用这些空闲的 INT32 周期在寄存器内实时执行无状态 Philox 哈希，可将掩码的 HBM 占用从 $O(N)$ 字节压缩为**恒定 4 字节（单个 `int32` seed）**，同时彻底消除掩码的 HBM 读写流量！
</div>

## 二、硬件数据通路对比：有状态掩码 vs 无状态 Philox

下面通过前向、HBM 持久态与反向全链路，对比**基线有状态掩码 Dropout** 与 **Triton 无状态 Seeded Dropout** 在 GPU 内存层级中的数据流动差异：

```text
================================================================================
方案 A：传统/基线有状态掩码 Dropout（Stateful Mask Dropout）
================================================================================
[前向 Forward]
  HBM: x (2N B) ─────▶ SM 寄存器 ──▶ y = where(M, x/(1-p), 0) ──▶ HBM: y (2N B)
  RNG 核 ──▶ HBM: mask M (1N B 或 4N B) ──▶ (若未融合还需再次读入 SM!)
                  │
                  ▼  【激活持久化阶段：占用 1N ~ 4N 字节 HBM，持续至反向结束】
                  │
[反向 Backward]   ▼
  HBM: dy (2N B) ────▶ SM 寄存器 ──▶ dx = where(M, dy/(1-p), 0) ──▶ HBM: dx (2N B)
  HBM: mask M (1N B) ─▶ SM 寄存器 （额外 1N B HBM 读取流量！）

================================================================================
方案 B：Triton 无状态 Seeded Dropout（Stateless Philox CBRNG）
================================================================================
[前向 Forward]
  HBM: x (2N B) ─────▶ SM 寄存器 ──┐
                                   ├──▶ y = where(u>p, x/(1-p), 0) ──▶ HBM: y (2N B)
  (seed, offsets) ──▶ [寄存器内 Philox 4x32-10] ──▶ u ~ U[0,1)
       │                   (零 HBM 掩码读写!)
       ▼  【激活持久化阶段：仅在 Autograd Context 保存单个 int32 seed = 4 Bytes!】
       │
[反向 Backward]
  HBM: dy (2N B) ────▶ SM 寄存器 ──┐
                                   ├──▶ dx = where(u>p, dy/(1-p), 0) ──▶ HBM: dx (2N B)
  (同 seed, offsets) ▶ [寄存器内 Philox 4x32-10] ──▶ 完全一致的 u ~ U[0,1)
```

## 三、深度推导：Inverted Dropout 数学一致性与反向传播

### 3.1 前向期望与方差保持（Inverted Dropout）

设输入向量为 $x \in \mathbb{R}^N$，失活概率为 $p \in [0, 1)$。对于每个元素 $i \in \{0, \dots, N-1\}$，构造独立同分布的伯努利随机变量：

$$M_i = \mathbb{I}\!\left[u_i > p\right] \sim \text{Bernoulli}(1 - p), \quad u_i \sim \mathcal{U}[0, 1)$$

训练阶段采用**反向缩放（Inverted Dropout）**：

$$y_i = \frac{M_i}{1 - p} \cdot x_i = \begin{cases} \dfrac{x_i}{1 - p}, & u_i > p \quad (\text{概率 } 1 - p) \\ 0, & u_i \le p \quad (\text{概率 } p) \end{cases}$$

由此可直接推导出条件期望与条件方差：

$$\mathbb{E}[y_i \mid x_i] = (1 - p) \cdot \frac{x_i}{1 - p} + p \cdot 0 = x_i$$

$$\operatorname{Var}(y_i \mid x_i) = \mathbb{E}[y_i^2 \mid x_i] - (\mathbb{E}[y_i \mid x_i])^2 = (1 - p)\frac{x_i^2}{(1 - p)^2} - x_i^2 = \frac{p}{1 - p} x_i^2$$

由于训练阶段输出的期望与推理阶段（$p = 0, y_i = x_i$）严格一致，推理期无需任何额外缩放系数，也避免了无缩放方案导致下游激活范数突增、Softmax 有效温度 $\tau_{\text{eff}}$ 被人为压低（分布过度尖锐化）的数值偏移问题。

### 3.2 反向传播的无状态确定性重放

由于前向映射 $y_i = \frac{M_i}{1 - p} x_i$ 关于 $x_i$ 是逐元素线性函数，反向传播梯度为：

$$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial y_i} \cdot \frac{\partial y_i}{\partial x_i} = \frac{M_i}{1 - p} \cdot \frac{\partial \mathcal{L}}{\partial y_i}$$

关键性质在于：在无状态计数型 PRNG 下，$M_i = \mathbb{I}[\operatorname{Philox}(\text{seed}, i) > p]$ 是 `(seed, i)` 的**纯数学函数（无副作用、无历史依赖）**。因此反向核函数与前向核函数结构完全相同——只需将输入指针从 `x_ptr` 换为 `dy_ptr`，输出指针换为 `dx_ptr`，传入**完全相同的 `seed`**，即可在任意线程块调度顺序下比特级精确复现前向掩码 $M_i$。

## 四、深入内核：Philox 4×32-10 无状态计数型 PRNG 剖析

### 4.1 为什么经典递归 PRNG 不适合 GPU？

传统的线性同余（LCG）或梅森旋转（MT19937）属于**状态递归型（State-Transition）**生成器：$s_{t+1} = f(s_t)$。在拥有数十万并发线程的 GPU 上存在致命缺陷：

- **庞大状态开销**：MT19937 单条随机流需要 624 个 `uint32`（约 $2.5\text{ KB}$ 状态）。若为 10 万个逻辑线程各维护独立状态，仅 RNG 状态就需消耗 $250\text{ MB}$ 显存且无法驻留寄存器。
- **串行依赖与难以随机跳步**：若要计算第 $i$ 个元素的随机数，不能在 $O(1)$ 时间内直接跳转（Jump-ahead），因此无法用同一个核函数按任意分块/切片方式重算指定子块的掩码。

### 4.2 计数型 PRNG（CBRNG）与 Philox 4×32-10 数学结构

Salmon 等人（SC 2011, [SALMON2011]）提出**计数型伪随机数生成器（Counter-Based PRNG, CBRNG）**：摒弃复杂的状态递归，令状态递推退化为最简单的计数器 $n \mapsto n + 1$，而将全部统计随机性交给一个无状态的**带密钥双射混合函数（Bijective Keyed Mixing Function）** $b_k$：

$$y = b_k(n)$$

在 Triton 的 `triton/language/random.py` 中，`tl.rand(seed, offsets)` 底层调用的正是 **Philox 4×32-10**（4 个 32 位计数器字，10 轮加密风格 SPN 置换网络）：

1. **输入打包（初始化 128-bit 计数器与 64-bit 密钥）**：
   - 将 64 位种子（或零扩展后的 32 位 `seed`）拆分为两个 32 位密钥字：
     $$k_0 = \text{seed} \ \& \ \texttt{0xFFFFFFFF}, \quad k_1 = (\text{seed} \gg 32) \ \& \ \texttt{0xFFFFFFFF}$$
   - 将当前元素偏移量装入 4 字计数器状态 $(c_0, c_1, c_2, c_3) = (\text{offsets}, 0, 0, 0)$（注：在 `tl.rand` 中仅取 $c_0$ 输出，而 `tl.rand4x` 可同时利用最终输出的全部 4 个 32 位字 $(c_0, c_1, c_2, c_3)$！）。

2. **单轮 Philox 置换（重复 $R = 10$ 轮）**：
   每一轮利用 GPU 原生支持的高效 32×32→64 位无符号整数乘法指令（PTX `mul.lo.u32` / `mul.hi.u32`），无需任何查找表（S-box），从而彻底避免共享内存 Bank Conflict 与缓存抖动：
   $$\text{hi}_0, \text{lo}_0 = \operatorname{mul64}(M_0, c_0), \qquad \text{hi}_1, \text{lo}_1 = \operatorname{mul64}(M_1, c_2)$$
   其中乘数常量为 $M_0 = \texttt{0xD2511F53}$、$M_1 = \texttt{0xCD9E8D57}$。随后执行交叉异或与字置换：
   $$c_0' = \text{hi}_1 \oplus c_1 \oplus k_0, \qquad c_1' = \text{lo}_1$$
   $$c_2' = \text{hi}_0 \oplus c_3 \oplus k_1, \qquad c_3' = \text{lo}_0$$
   每轮结束后，按 Weyl 序列常量（分别源自黄金分割比与 $\sqrt{3}-1$ 的分数部分）更新子密钥：
   $$k_0' = (k_0 + W_0) \bmod 2^{32}, \quad k_1' = (k_1 + W_1) \bmod 2^{32}$$
   其中 $W_0 = \texttt{0x9E3779B9}$、$W_1 = \texttt{0xBB67AE85}$。

3. **从 `uint32` 到 $[0, 1)$ 均匀 `float32` 映射（`uint_to_uniform_float`）**：
   10 轮混合后，$c_0, c_1, c_2, c_3$ 在 TestU01 BigCrush 统计套件上实现零失败通过。Triton 的 `uint_to_uniform_float(x)` 将 32 位无符号随机整数映射到半开区间 $[0, 1)$（例如将有符号解释的绝对值/无符号位右移对齐至 FP32 23 位尾数并乘以缩放常数，或通过 IEEE-754 位构造避免舍入至 $1.0$）：
   - 对 31 位有效随机位执行 $\text{scale} = 4.6566127342 \times 10^{-10} \approx (2^{31} - 1)^{-1}$（Triton 实际实现将 `int32` 最高位掩码或 `abs` 后与 `4.6566127342e-10` 结合并处理边界，确保输出严格落在 $[0, 1)$ 内且不产生 $1.0$）。

### 4.3 Roofline 与算术强度分析：为什么寄存器算 Philox 几乎“免费”？

让我们定量评估在 NVIDIA H100 SXM（HBM3 带宽 $3350\text{ GB/s}$，INT32 吞吐 $\approx 33.5\text{ TOPS}$）上执行 BF16（$2\text{ B/elem}$）Seeded Dropout 的硬件瓶颈：

- **访存流量**：每元素读 1 次 `x`（$2\text{ B}$）+ 写 1 次 `output`（$2\text{ B}$）= **$4\text{ Bytes/elem}$**。
- **硬件算存平衡点（Ridge Point）**：
  $$\text{INT32 Machine Balance} = \frac{33.5\text{ TOPS}}{3.35\text{ TB/s}} = 10\text{ INT32 ops/Byte}$$
  也就是说，在读写每个元素（$4\text{ Bytes}$）的访存时间窗口内，SM 的 INT32 单元**白白拥有 $4 \times 10 = 40$ 条整数指令的发射配额**！
- **单轮 Philox 开销**：每轮包含 2 次 `mul.lo`、2 次 `mul.hi`、4 次 `xor`、2 次 `add`，共约 10–12 条 INT32 指令；10 轮共约 **110–120 条 INT32 指令**。
  - 若使用 `tl.rand(seed, offsets)`（10 轮生成 4 个字但仅消费 1 个字）：均摊每元素约 $115$ 条 INT32 指令，略高于 40 ops 平衡点，会轻微偏向 INT32 Compute-Bound。
  - 若使用 **`tl.rand4x(seed, offsets)`**（10 轮生成 4 个独立随机数同时服务 4 个连续元素）：均摊每元素仅需 **$\approx 29$ 条 INT32 指令 $< 40\text{ ops}$**！此时 Philox 运算时间被 HBM 访存延迟**100% 隐藏**，有效带宽直逼硬件物理极限（$90\%+$ HBM 峰值）！
  - 此外，在 FlashAttention 等对统计强度要求允许 7 轮的场景中，将 `n_rounds` 从 10 降至 7（`tl.rand(seed, offsets, n_rounds=7)`，即 Philox 4×32-7，依然通过 BigCrush）可再砍掉 30% ALU 开销。

## 五、大规模 Transformer 训练的显存与带宽收益量化

考虑一个典型的中等规模 Transformer 块（例如 7B–13B 级别模型配置）：批大小 $B = 4$，序列长度 $S = 4096$，注意力头数 $H = 32$，隐藏维度 $D = 4096$，层数 $L = 32$，采用 BF16（$2\text{ Bytes/elem}$）混合精度训练。

在每一层 Transformer 中，常见的 Dropout 位置包括：
1. **Attention Score Dropout**：作用于 $P = \text{softmax}(QK^\top / \sqrt{d_k})$，张量形状 $[B, H, S, S]$，元素总数 $N_{\text{attn}} = B H S^2$。
2. **Residual / FFN Dropout**（通常 2 处，Attention 输出投影后与 FFN 输出投影后）：张量形状 $[B, S, D]$，元素总数 $N_{\text{res}} = 2 B S D$。

代入上述具体数值：

$$N_{\text{attn}} = 4 \times 32 \times 4096^2 = 2.147 \times 10^9\text{ elements / layer}$$

$$N_{\text{res}} = 2 \times 4 \times 4096 \times 4096 = 1.342 \times 10^8\text{ elements / layer}$$

全模型 $L = 32$ 层的显存占用与单步前后向 HBM 流量对比如下表所示：

| 对比维度 | 基线 `int32` 掩码（教程 Baseline） | PyTorch `uint8/bool` 掩码 | Triton `Seeded Dropout`（Philox） | 相对 PyTorch 节省 |
| :--- | :---: | :---: | :---: | :---: |
| **每元素掩码显存** | $4\text{ B}$ | $1\text{ B}$ | **$0\text{ B}$（全张量仅 4 B）** | **$-100\%$** |
| **单层 Attention 掩码显存** | $8.00\text{ GiB}$ | $2.00\text{ GiB}$ | **$4\text{ Bytes}$** | 省 **$2.00\text{ GiB/层}$** |
| **32 层 Attention 掩码总显存** | $256.0\text{ GiB}$ | $64.0\text{ GiB}$ | **$128\text{ Bytes}$** | 省 **$64.0\text{ GiB}$** |
| **32 层 Residual/FFN 掩码总显存** | $16.0\text{ GiB}$ | $4.0\text{ GiB}$ | **$256\text{ Bytes}$** | 省 **$4.0\text{ GiB}$** |
| **单次前+反向 HBM 流量（BF16）** | $16N\text{ B}$（含单独生成与读取） | $10N\text{ B}$（前向 $5N$ + 反向 $5N$） | **$8N\text{ B}$（前向 $4N$ + 反向 $4N$）** | **带宽流量 $-20\%$** |

<div class="callout" markdown="1">
**关键观察**：当序列长度 $S = 4096$ 时，仅 32 层的 Attention Dropout `uint8` 掩码就会吃掉 **$64\text{ GiB}$** 显存——几乎耗尽一整张 80GB H100！这正是 **FlashAttention（Tutorial 06）** 必须彻底放弃物化 $O(S^2)$ 掩码、转而采用本课的 `(seed, 2D_offset)` 无状态 Philox 生成器在 SRAM Tile 中即时计算并反向重算的根本物理原因。
</div>

## 六、官方代码逐行工程审视与生产级注意事项

审视官方 `_seeded_dropout` 内核中的核心实现细节：

```python
pid = tl.program_id(axis=0)
block_start = pid * BLOCK_SIZE
offsets = block_start + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
x = tl.load(x_ptr + offsets, mask=mask)
random = tl.rand(seed, offsets)
x_keep = random > p
output = tl.where(x_keep, x / (1 - p), 0.0)
tl.store(output_ptr + offsets, output, mask=mask)
```

在将其迁移至生产级算子库时，需特别注意以下四点微架构细节：

1. **除法的指令开销**：`x / (1 - p)` 会在每元素上触发浮点除法或倒数近似指令。若在主机端预计算标量 `inv_keep_prob = 1.0 / (1.0 - p)` 传入核函数，并将 `x / (1 - p)` 替换为 `x * inv_keep_prob`，可将除法降级为单周期 `FMUL`（同时当 $p = 1.0$ 时可在主机端直接拦截返回全零张量，防止 `0.0 / 0.0 = NaN`）。
2. **`offsets` 的数据类型与 32 位溢出**：`tl.arange(0, BLOCK_SIZE)` 返回 `int32`，`pid * BLOCK_SIZE` 默认按 `int32` 运算。当张量元素总数 $N > 2^{31} - 1 \approx 2.14 \times 10^9$（如超大 Batch×Seq Attention 张量）时，`block_start` 会发生有符号 32 位整型溢出！生产代码应将地址指针偏移升为 `tl.int64`（`pid.to(tl.int64) * BLOCK_SIZE`），并将 64 位偏移的低/高 32 位分别喂给 Philox 计数器的 $(c_0, c_1)$。
3. **非连续张量（Strided Tensor）与逻辑偏移解耦**：`_seeded_dropout` 断言了 `assert x.is_contiguous()`，并直接把物理内存偏移 `offsets` 传给 `tl.rand(seed, offsets)`。对于二维切片、转置或带步长（stride）的视图张量，必须将**物理访存地址偏移**（依赖 `stride_m, stride_n`）与**逻辑随机数偏移**（仅依赖逻辑坐标 `(row, col)`）分离，才能保证随机掩码语义不随内存排布而改变（详见下方官方练习解答）。
4. **严格区分不同层 / 不同训练步的 `seed`**：如果前向传播中多层或多步复用了同一个 `seed`，这些层将收到完全相同的 0/1 掩码，破坏独立同分布假设。工程上通常从主 RNG 采样唯一的 `int64`/`int32` seed，或使用 `(base_seed + step * NUM_LAYERS + layer_id)` 进行确定性派发。

## 七、官方练习完整解答与深度思考题

{% details 官方练习 1 & 2 完整解答：支持按行独立种子与任意步长的二维 Matrix Seeded Dropout（含练习 3 架构提示） %}

### 题目回顾（官方 Exercises 1 & 2）

1. 将 `_seeded_dropout` 扩展到二维矩阵 $X \in \mathbb{R}^{M \times N}$ 上，接收一个长度为 $M$ 的种子向量 `seeds`——**每一行使用自己独立的随机种子 `seeds[row]`**。
2. 支持**任意二维步长（striding）**，即输入 `x` 与输出 `output` 可以是非连续张量（例如经过 `.transpose()` 或切片得到的视图），不再依赖 `assert x.is_contiguous()`。

### 设计要点拆解

- **二维分块网格（2D Grid）**：
  沿行维度（`axis=0`）切分步长 `BLOCK_SIZE_M`，沿列维度（`axis=1`）切分步长 `BLOCK_SIZE_N`：
  $$\text{grid} = \left(\left\lceil \frac{M}{\text{BLOCK\_SIZE\_M}} \right\rceil,\; \left\lceil \frac{N}{\text{BLOCK\_SIZE\_N}} \right\rceil\right)$$
- **逻辑坐标与物理地址严格分离**：
  - 逻辑行索引 `offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)`（形状 `[BLOCK_SIZE_M]`）；
  - 逻辑列索引 `offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)`（形状 `[BLOCK_SIZE_N]`）；
  - **输入物理地址**：`x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn`；
  - **输出物理地址**：`y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn`；
  - **按行种子加载与广播**：从 `seeds_ptr + offs_m * stride_seed` 加载本块对应的行种子 `row_seeds`（形状 `[BLOCK_SIZE_M]`），通过广播形成 `[BLOCK_SIZE_M, 1]`，与 `[1, BLOCK_SIZE_N]` 形状的逻辑列偏移 `offs_n[None, :]` 共同传入 `tl.rand(row_seeds[:, None], offs_n[None, :])`！
- **为什么 Philox 偏移只传 `offs_n[None, :]` 而不是全局线性偏移？**
  因为每一行已拥有独立的 `row_seeds[m]`，只要将**逻辑列索引 `offs_n`** 作为该行 Philox 计数器偏移，即可保证：
  1. 无论 `BLOCK_SIZE_N` 如何选择（如 128 vs 1024），同一行同一列 `(m, n)` 得到的随机数完全一致；
  2. 无论张量是行优先（row-major）、列优先（转置视图）还是带填充步长（padded stride），只要逻辑位置 `(m, n)` 与行种子 `seeds[m]` 相同，生成的掩码严格比特一致！

### 完整可运行 Triton 实现

```python
import torch
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def _seeded_dropout_2d(
    x_ptr,
    output_ptr,
    seeds_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    stride_seed,
    p,
    inv_keep_prob,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    # 二维 Program ID：负责矩阵中一个 [BLOCK_SIZE_M, BLOCK_SIZE_N] 子块
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # 逻辑行列坐标（升级为 int64 用于大张量物理指针算术，防止 stride 乘法溢出）
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # 1. 加载本子块各行对应的独立种子，形状 [BLOCK_SIZE_M]
    row_seeds = tl.load(
        seeds_ptr + offs_m.to(tl.int64) * stride_seed,
        mask=mask_m,
        other=0,
    )

    # 2. 按任意二维步长加载输入子块
    x_ptrs = (
        x_ptr
        + offs_m[:, None].to(tl.int64) * stride_xm
        + offs_n[None, :].to(tl.int64) * stride_xn
    )
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # 3. 无状态 Philox 生成：按行广播 seed [BM, 1]，按列广播逻辑偏移 [1, BN]
    #    注意：tl.rand 要求 offsets 为 int32，offs_n 在常规列宽内安全使用 int32
    random = tl.rand(row_seeds[:, None], offs_n[None, :])
    x_keep = random > p

    # 4. 反向缩放并按输出步长写回（乘以预计算的倒数，避免逐元素浮点除法）
    output = tl.where(x_keep, x * inv_keep_prob, 0.0)
    y_ptrs = (
        output_ptr
        + offs_m[:, None].to(tl.int64) * stride_ym
        + offs_n[None, :].to(tl.int64) * stride_yn
    )
    tl.store(y_ptrs, output, mask=mask_2d)


def seeded_dropout_2d(
    x: torch.Tensor,
    p: float,
    seeds: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    assert x.ndim == 2, f"Expected 2D matrix, got {x.ndim}D"
    M, N = x.shape
    assert seeds.ndim == 1 and seeds.shape[0] == M, "seeds must have shape (M,)"
    assert 0.0 <= p < 1.0, "p must be in [0, 1)"

    if out is None:
        out = torch.empty_like(x)
    assert out.shape == x.shape

    inv_keep_prob = 1.0 / (1.0 - p)
    BLOCK_SIZE_M = 32
    BLOCK_SIZE_N = 64
    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))

    _seeded_dropout_2d[grid](
        x,
        out,
        seeds,
        M,
        N,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        seeds.stride(0),
        p,
        inv_keep_prob,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
    )
    return out


# ===== 正确性与非连续步长不变性自测 =====
if __name__ == "__main__":
    # 构造非连续输入（转置 + 切片步长）与非 2 的幂次尺寸，检验边界 Mask 与 Stride 支持
    base = torch.randn((150, 100), device=DEVICE)
    x_noncontig = base.t()[::2, 1::3]  # 非连续二维视图，shape = (50, 50)
    assert not x_noncontig.is_contiguous()

    M, N = x_noncontig.shape
    # 让第 0 行和第 1 行共享相同 seed，验证同种子行产生完全一致的掩码模式
    seeds = torch.arange(1000, 1000 + M, dtype=torch.int32, device=DEVICE)
    seeds[1] = seeds[0]

    y_noncontig = seeded_dropout_2d(x_noncontig, p=0.5, seeds=seeds)
    y_contig = seeded_dropout_2d(x_noncontig.contiguous(), p=0.5, seeds=seeds)

    # 验证 1：非连续视图与连续副本结果严格逐比特一致
    torch.testing.assert_close(y_noncontig, y_contig, atol=0.0, rtol=0.0)
    # 验证 2：seeds[0] == seeds[1] => 两行零/非零掩码位置完全重合
    assert torch.equal(y_noncontig[0] != 0, y_noncontig[1] != 0)
    # 验证 3：不同种子行掩码相互独立（几乎不可能全等）
    assert not torch.equal(y_noncontig[0] != 0, y_noncontig[2] != 0)
    print("All 2D strided row-seeded dropout assertions passed!")
```

### 延伸：官方 Exercise 3（稀疏 Johnson-Lindenstrauss 变换）实现蓝图

对于维度为 $x \in \mathbb{R}^{B \times d}$ 到 $y \in \mathbb{R}^{B \times k}$（$k \ll d$）的稀疏随机投影 $y = x R$，其中 $R \in \mathbb{R}^{d \times k}$ 每个元素以概率 $1 - s$ 为 $0$、以概率 $s/2$ 为 $+\frac{1}{\sqrt{s k}}$、以概率 $s/2$ 为 $-\frac{1}{\sqrt{s k}}$（Achlioptas / Sparse JL 构造）：

- 若显式物化 $R$，需耗费 $O(d \cdot k)$ 显存与 HBM 读带宽；
- 利用 Triton 的无状态 Philox 生成器，只需参照 Tutorial 03（GEMM）的二维分块外循环（沿 $d$ 维按 `BLOCK_SIZE_K` 步进），在每个 K-tile 内直接根据全局坐标 `offs_k[:, None] * k_dim + offs_n[None, :]` 调用 `u = tl.rand(seed, r_offsets)` **在片上寄存器中即时合成矩阵块 $R_{\text{tile}}$**：
  $$R_{\text{tile}} = \text{where}\!\left(u < \frac{s}{2},\; +\alpha,\; \text{where}(u < s,\; -\alpha,\; 0.0)\right), \quad \alpha = \frac{1}{\sqrt{s k}}$$
  随后直接喂入 `acc += tl.dot(x_tile, r_tile)`。整个投影矩阵 $R$ **从不落地 HBM**，将显存开销降至 4 字节（仅存单个 `seed`）！

{% enddetails %}

{% details 深度推导与工程实战 1：PyTorch Autograd 前反向封装与 `tl.rand4x` 四倍 ALU 摊销优化 %}

### 问题陈述

1. 如何将 `_seeded_dropout` 封装为标准的 `torch.autograd.Function`，使训练中正向保存的状态仅为一个 Python 整数 `seed`（零张量显存开销）？
2. 为什么在 H100/A100 上对大规模张量使用 `tl.rand(seed, offsets)` 可能无法跑满 HBM 带宽，如何利用 `tl.rand4x` 将每元素 Philox 整数指令数降低 $4\times$？

### 完整解答

#### 1. 零显存状态的 `torch.autograd.Function` 封装

```python
class SeededDropoutFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: float, seed: int | None = None):
        if p == 0.0:
            ctx.p = 0.0
            return x
        if seed is None:
            # 从 PyTorch 当前 RNG 抽取一个 32 位整数作为本次调用的唯一无状态种子
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        ctx.p = p
        ctx.seed = seed  # 仅保存标量，零 GPU 张量引用！
        return seeded_dropout(x.contiguous(), p=p, seed=seed)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.p == 0.0:
            return grad_output, None, None
        # 复用完全相同的核函数与 ctx.seed，确定性重算掩码并施加于 grad_output
        grad_input = seeded_dropout(grad_output.contiguous(), p=ctx.p, seed=ctx.seed)
        return grad_input, None, None
```

> **注意**：`ctx.save_for_backward(...)` 仅用于保存张量；像 `p`、`seed` 这样的标量元数据直接挂在 `ctx` 属性上即可，反向完成后自动释放，GPU 显存额外占用严格为 **0 Bytes**。

#### 2. `tl.rand4x` 向量化四倍吞吐推导

回顾 Philox 4×32-10 的底层结构：执行一次 10 轮 Philox 变换本身就会同时产出 **4 个统计独立的 32 位均匀随机数** $(r_0, r_1, r_2, r_3)$。

- 调用 `tl.rand(seed, offsets)` 时，Triton 内部执行了完整的 4 路 Philox 10 轮计算，但最终**丢弃了 $r_1, r_2, r_3$，只返回 $r_0$**，白白浪费了 75% 的整数 ALU 算力！
- 改用 `r0, r1, r2, r3 = tl.rand4x(seed, base_offsets)` 后，每个 Program 处理 `4 * BLOCK_SIZE` 个连续元素（或按 4 路交错偏移处理 4 块数据），单次 Philox 计算同时驱动 4 个元素的掩码判定与缩放写回：

```python
@triton.jit
def _seeded_dropout_4x(
    x_ptr,
    output_ptr,
    n_elements,
    p,
    inv_keep_prob,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # 每个 Program 覆盖 4 * BLOCK_SIZE 个元素
    base = pid * (4 * BLOCK_SIZE) + tl.arange(0, BLOCK_SIZE)
    off0 = base
    off1 = base + BLOCK_SIZE
    off2 = base + 2 * BLOCK_SIZE
    off3 = base + 3 * BLOCK_SIZE

    # 单次 Philox 4x32-10 生成 4 组独立均匀随机数，ALU 开销直降 4 倍！
    r0, r1, r2, r3 = tl.rand4x(seed, base)

    for off, r in ((off0, r0), (off1, r1), (off2, r2), (off3, r3)):
        mask = off < n_elements
        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        y = tl.where(r > p, x * inv_keep_prob, 0.0)
        tl.store(output_ptr + off, y, mask=mask)
```

*（注：上述 Python `for` 循环在 Triton JIT 编译期会被 `static_range` 风格完全展开为 4 段无分支的连续访存与计算指令；也可展开写成 4 组显式语句以获得最佳寄存器指令级并行 ILP。）*

**量化收益**：每元素 INT32 指令数从 $\approx 115$ 降至 $\approx 29$，远低于 H100 的 $40\text{ ops/4B}$ 算存平衡点，确保内核 100% 处于 HBM Memory-Bound 区间。

{% enddetails %}

{% details 深度自测题 2：Seed 冲突、梯度检查点与 FlashAttention-2 二维偏移设计 %}

### 思考问题

1. **Seed 冲突陷阱**：假设某工程师在 32 层 Transformer 中，对每一层的 Residual Dropout 都写了 `seed = step`（以全局训练步数作为 seed），且每层输入张量形状完全相同。这会导致什么统计与训练后果？应当如何修正？
2. **FlashAttention-2 中的无状态 Dropout**：在 FlashAttention-2 中，注意力分数矩阵 $P \in \mathbb{R}^{B \times H \times S \times S}$ 被切成 $B_r \times B_c$ 的片上小块，前向按 $Q$ 分块外循环（并行化 $Q$ 行块），而反向为了减少原子加，往往按 $K, V$ 分块外循环（并行化 $K, V$ 列块）。**前后向遍历分块的循环顺序和块大小 $(B_r, B_c)$ 甚至都可能不同！** 如何保证前向与反向施加在 $(b, h, i, j)$ 位置上的 Dropout 掩码完全一致？

### 完整解析

#### 1. Seed 冲突导致的跨层完全相关性

如果第 $l_1$ 层和第 $l_2$ 层使用相同的 `seed = step` 且张量长度相同，那么对于任意元素索引 $i$：

$$u_i^{(l_1)} = \operatorname{Philox}(\text{step}, i) \equiv \operatorname{Philox}(\text{step}, i) = u_i^{(l_2)} \implies \operatorname{Corr}\!\left(M_i^{(l_1)}, M_i^{(l_2)}\right) = 1$$

这等价于**所有 32 层在同一训练步中将完全相同的特征通道/隐藏单元同步置零**！在残差网络（$h_{l+1} = h_l + \text{Dropout}(F_l(h_l))$）中，这会造成某些通道整条前向路径完全丢失非线性更新，严重破坏 Dropout 近似指数级子网络集成的正则化假设。

**工程修正方案**（二选一，且需在多卡 DP/TP 间区分 `rank`）：
- **方案 A（独立种子派生）**：为每个 Dropout 调用点分配唯一的 `(base_seed, step, layer_id, site_id, rank)` 哈希值作为 64-bit `seed`，或在 CPU/GPU 主流中顺序递增 `philox_seed`；
- **方案 B（固定 Seed + 切分 Offset 空间）**：保持单步内 `seed` 不变，为第 $k$ 个 Dropout 算子传入互不重叠的起始 `base_offset_k`（满足 `base_offset_{k+1} >= base_offset_k + numel_k`）。这正是 PyTorch CUDA `PhiloxCudaState` 与 `curand_init` 采用的 `subsequence / offset` 划分思想。

#### 2. FlashAttention-2 跨循环顺序的 2D 全局坐标偏移

正因为 `tl.rand(seed, offset)` 是**无状态纯函数**，掩码值**只取决于 `(seed, global_offset)`，与线程块大小 $(B_r, B_c)$、Grid 维度、外循环顺序（先 $Q$ 后 $K$ 还是先 $K$ 后 $Q$）完全无关**！

因此，在 FlashAttention-2 的前向与反向内核中，只要约定统一的 4D→1D 全局逻辑坐标映射：

$$\text{offset}(b, h, i, j) = \Big(\big((b \cdot H + h) \cdot S + i\big) \cdot S + j\Big)$$

（或者为每个 `(b, h)` 头独立派生 `seed_bh = seed + b * H + h`，再令单头内 2D 偏移为 `offs_m[:, None] * S + offs_n[None, :]` 以避免 32 位整型溢出），那么：
- 前向在 $(B_r^{\text{fwd}} \times B_c^{\text{fwd}})$ 的 SRAM Tile 中计算 `tl.rand(seed_bh, offs_m[:, None] * S + offs_n[None, :]) > p`；
- 反向即便采用完全不同的分块尺寸 $(B_r^{\text{bwd}} \times B_c^{\text{bwd}})$ 与转置的外循环遍历顺序，只要对同一 `(b, h, i, j)` 传入相同的 `seed_bh` 与 `i * S + j`，所重算出的布尔掩码保证**100% 比特级一致**，且全程无需向 HBM 写入 1 比特的 $O(S^2)$ 掩码矩阵！

{% enddetails %}
