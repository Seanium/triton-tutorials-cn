如果说 Tutorial 01（Vector Addition）教会了我们如何用 Triton 写出第一个能跑通的 GPU 内核，那么 **Tutorial 02（Fused Softmax）** 则是真正跨入 **ML Systems 性能优化核心领地**的第一课：用**片上 SRAM 驻留（On-Chip Residency）**消灭冗余 HBM 往返，并用**持久内核（Persistent Kernel）+ 动态占用率调度（Occupancy-Aware Scheduling）**将带宽受限算子推向硬件 Roofline 极限。

本篇交互精学指南将完整拆解 Fused Softmax 的六大底层工程支柱：HBM 精确流量账本、Roofline 算术强度分析、Safe Softmax 数值边界与 `-inf` 掩码语义、持久行循环与 CUDA/HIP 占用率公式、官方曲线性能法医分析，以及超长列宽下向 **Online Softmax / FlashAttention** 演进的硬件临界点。

## 1. 学习地图：Softmax 在系统栈中的位置与 Roofline 瓶颈

在现代 Transformer 架构中，Softmax 同时出现在两类核心热点路径上：
1. **注意力权重归一化**：对 $Q K^\top / \sqrt{d_k} \in \mathbb{R}^{S \times S}$ 按行执行 Softmax；
2. **输出层词表概率分布**：对分类头 Logits $\in \mathbb{R}^{(B \cdot S) \times V}$ 按词表维 $V$ 执行 Softmax。

从计算复杂度与访存复杂度的比值——即**算术强度（Arithmetic Intensity, AI）**——来看，Softmax 属于典型的**极度显存带宽受限（Memory-Bandwidth Bound）算子**。对 $x \in \mathbb{R}^{M \times N}$（每元素占 $b$ 字节，如 FP32 时 $b=4$，BF16 时 $b=2$）：

- **总浮点运算量（FLOPs）**：行最大值比较（$N$）+ 减法（$N$）+ 指数（$N$）+ 求和（$N$）+ 除法（$N$），合计约 $5MN$ 次标量浮点运算。
- **朴素 Eager 实现的 HBM 读写总量**：$(8MN + 4M) \cdot b$ 字节，算术强度仅约：
  $$\text{AI}_{\text{eager}} \approx \frac{5MN}{8MN \cdot b} = \frac{0.625}{b}\ \text{FLOP/Byte}$$
- **单遍融合内核的 HBM 读写总量**：$2MN \cdot b$ 字节（1 次读取 + 1 次写回），算术强度提升至：
  $$\text{AI}_{\text{fused}} = \frac{5MN}{2MN \cdot b} = \frac{2.5}{b}\ \text{FLOP/Byte}$$

即使在 FP16/BF16（$b=2$）且完成融合的情况下，$\text{AI}_{\text{fused}} = 1.25\ \text{FLOP/Byte}$；对比 NVIDIA H100 SXM 的 FP32 算术强度拐点（Ridge Point）$\approx 67\text{ TFLOP/s} \div 3.35\text{ TB/s} \approx 20\text{ FLOP/Byte}$（Tensor Core FP16 拐点更接近 $300\text{ FLOP/Byte}$），Softmax **始终牢牢落在 Roofline 模型的左侧斜坡区（Bandwidth-Bound）**。因此，**削减 HBM 字节搬运量几乎等价于按比例缩短端到端执行时间**。

你可以使用下方的交互计算器，调节行数 $M$、列宽 $N$ 与目标 GPU 显存带宽，实时观察融合前后的 HBM 访存体积、理论延迟及单行 FP32 片上占用变化：

<div data-widget="triton-roofline-fusion"></div>

## 2. 精确 HBM 访存账本：8MN + 4M 到 2MN 的 4 倍 Roofline 极限

为什么 PyTorch 逐行调用基础算子组成的 `naive_softmax` 会产生高达 $8MN + 4M$ 个元素的 HBM 流量？因为在 Eager 执行模式下，每一个算子都会触发一次独立的 GPU Kernel 启动，其计算出的中间张量（`x_max`、`z`、`numerator`、`denominator`）必须**全部落盘写回 HBM**，随后再由下一个 Kernel **重新从 HBM 读回**。

### 2.1 逐算子 HBM 流量拆解表

设输入张量 $x \in \mathbb{R}^{M \times N}$，下面逐行核对 `naive_softmax(x)` 与融合内核 `softmax_kernel` 的 HBM 读写元素数：

| 执行步骤 | PyTorch 表达式（`naive_softmax`） | HBM 读取元素数 | HBM 写入元素数 | 阶段总读写 | 中间落盘张量 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Step 1 | `x_max = x.max(dim=1)[0]` | $MN$ | $M$ | $MN + M$ | `x_max` $(M,)$ |
| Step 2 | `z = x - x_max[:, None]` | $MN + M$ | $MN$ | $2MN + M$ | `z` $(M, N)$ |
| Step 3 | `numerator = torch.exp(z)` | $MN$ | $MN$ | $2MN$ | `numerator` $(M, N)$ |
| Step 4 | `denominator = numerator.sum(dim=1)` | $MN$ | $M$ | $MN + M$ | `denominator` $(M,)$ |
| Step 5 | `ret = numerator / denominator[:, None]` | $MN + M$ | $MN$ | $2MN + M$ | `ret` $(M, N)$ |
| **朴素合计** | **5 次独立 Kernel 启动** | **$5MN + 2M$** | **$3MN + 2M$** | **$8MN + 4M$** | **4 个中间张量** |
| **Triton 融合** | **1 次 `softmax_kernel` 启动** | **$MN$** | **$MN$** | **$2MN$** | **0（全部驻留片上）** |

由此直接得到两者在带宽受限下的理论加速比上限：

$$\text{Speedup}_{\text{Roofline}} = \frac{(5MN + 2M) + (3MN + 2M)}{MN + MN} = \frac{8MN + 4M}{2MN} = 4 + \frac{2}{N} \xrightarrow{N \gg 1} 4.0\times$$

### 2.2 片外 HBM 往返 vs. 片上 SRAM 驻留数据通路

```text
【朴素 Eager 实现：5 个独立 Kernel，8MN + 4M 次 HBM 往返】
  HBM (3.35 TB/s) ──(读 MN)──▶ [SM: max] ──(写 M)───▶ HBM (x_max)
  HBM (x, x_max)  ──(读 MN+M)─▶ [SM: sub] ──(写 MN)──▶ HBM (z)
  HBM (z)         ──(读 MN)──▶ [SM: exp] ──(写 MN)──▶ HBM (numerator)
  HBM (numerator) ──(读 MN)──▶ [SM: sum] ──(写 M)───▶ HBM (denominator)
  HBM (num, den)  ──(读 MN+M)─▶ [SM: div] ──(写 MN)──▶ HBM (ret)

【Triton Fused Softmax：1 个融合 Kernel，仅 2MN 次 HBM 读写】
  HBM ──(仅读 1 次 MN)──▶ ┌───────────────────────────────────────────┐
                          │  GPU SM 片上存储（Register File + SRAM）   │
                          │  带宽 > 20 TB/s，延迟 ~1–20 cycles        │
                          │                                           │
                          │  1. row = tl.load(..., other=-inf)        │
                          │  2. row_max = tl.max(row, axis=0)         │
                          │  3. num = tl.exp(row - row_max)           │
                          │  4. den = tl.sum(num, axis=0)             │
                          │  5. out = num / den                       │
                          └───────────────────────────────────────────┘
                                       ──(仅写 1 次 MN)──▶ HBM
```

<div class="callout" markdown="1">
**工程细节：为什么基准测试代码用 `2 * x.numel() * x.element_size()` 计算所有实现的 `GB/s`？**

请仔细查看 `benchmark` 中的公式：
```python
gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
```
这里采用的是**算法有效带宽（Effective Bandwidth）**而非硬件实际吞吐带宽：分子统一固定为 Softmax 算子理论上不可再缩减的最小流量（1 读 + 1 写 = $2MN \cdot b$ 字节）。这样做的好处是：**纵轴 `GB/s` 严格与执行速度（$1/\text{ms}$）成正比**。如果 `naive_softmax` 实际上打满了 100% 物理 HBM 带宽，但做了 $4\times$ 的冗余搬运，它在图上的有效带宽就会正好落在硬件峰值的 $\frac{1}{4}$ 处！此外，当张量总字节数小于 GPU L2 Cache（例如 A100 为 40 MB、H100 为 50 MB）时，部分中间张量可能命中 L2 而略微缩小差距；当 $M = 4096, N = 8192$（FP32 占 128 MB）远超 L2 时，中间张量彻底溢出至 HBM，4 倍差距便完整暴露。
</div>

## 3. 数值稳定性与掩码语义：Safe Softmax 与 `-inf` 填充

### 3.1 Safe Softmax 的平移不变性证明与溢出边界

标准 Softmax 定义为 $\text{Softmax}(x)_j = \frac{e^{x_j}}{\sum_{k=1}^{N} e^{x_k}}$。由于指数函数 $e^x$ 增长极快，不同精度浮点格式发生上溢（溢出为 `+inf`）的临界值极低：

| 浮点格式 | 指数位宽 | 最大有限表示值 $x_{\max}^{\text{fmt}}$ | $\exp(x)$ 上溢临界点 $\ln(x_{\max}^{\text{fmt}})$ |
| :--- | :---: | :---: | :---: |
| **FP16 (IEEE 754)** | 5 bit | $65504$ | **$x > 11.09$ 即溢出为 `inf`！** |
| **BF16** | 8 bit | $\approx 3.39 \times 10^{38}$ | $x > 88.72$ 溢出 |
| **FP32 (IEEE 754)** | 8 bit | $\approx 3.40 \times 10^{38}$ | $x > 88.72$ 溢出 |

只要行内存在任意一个元素超过临界点，分子与分母就会同时变成 `+inf`，最终产生 `inf / inf = NaN`。利用指数函数的乘除性质，对整行减去任意常数 $c$ 严格保持数学等价：

$$\text{Softmax}(x - c)_j = \frac{e^{x_j - c}}{\sum_{k=1}^{N} e^{x_k - c}} = \frac{e^{-c} \cdot e^{x_j}}{e^{-c} \cdot \sum_{k=1}^{N} e^{x_k}} = \frac{e^{x_j}}{\sum_{k=1}^{N} e^{x_k}}$$

当取 $c = m = \max_{1 \le k \le N} x_k$ 时，同时获得两条极强的数值保障：
1. **彻底消除上溢**：对所有 $j$ 均有 $x_j - m \le 0 \implies e^{x_j - m} \in [0, 1]$，绝不可能产生 `inf`；
2. **彻底消除分母下溢归零**：行内至少存在一个索引 $j^*$ 满足 $x_{j^*} = m$，故 $e^{x_{j^*} - m} = e^0 = 1$，从而分母必然满足 $\sum_{k=1}^{N} e^{x_k - m} \ge 1$，绝不会出现 `0 / 0 = NaN`。

### 3.2 为什么 `tl.load` 的越界填充值必须是 `-float('inf')`？

由于 Triton 要求 `tl.arange(0, BLOCK_SIZE)` 中的 `BLOCK_SIZE` 必须是 2 的幂（例如 `n_cols = 781` 时 `BLOCK_SIZE = 1024`，后 $243$ 个槽位为越界填充位），加载语句写作：

```python
mask = col_offsets < n_cols
row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
```

下面逐步追踪这 $243$ 个越界槽位在后续三条指令中的数学行为，并与错误填充 `other=0.0` 进行对比：

| 计算阶段 | 正确填充 `other = -float('inf')` | 错误填充 `other = 0.0`（常见 Bug！） |
| :--- | :--- | :--- |
| `m = tl.max(row, axis=0)` | $\max(x_{0..N-1}, -\infty) = \max_{j<N} x_j$（对任意实数均正确） | 若真实元素全为负数（如 $[-5, -3]$），`m` 会被错误拉高到 `0.0`！ |
| `num = tl.exp(row - m)` | $(-\infty) - m = -\infty \implies e^{-\infty} = 0.0$ | $0.0 - m \implies e^{-m} \neq 0$（例如 $m=0$ 时贡献 $e^0 = 1.0$）！ |
| `den = tl.sum(num, axis=0)` | 越界位贡献 $0.0$，分母精确等于 $\sum_{j<N} e^{x_j - m}$ | 越界位额外累加 $(B - N)\cdot e^{-m}$，**彻底污染整行概率和**！ |
| `tl.store(..., mask=mask)` | 越界位被 `mask` 屏蔽，不写回显存 | 同左，但有效位置写回的值已被污染 |

<div class="callout" markdown="1">
**边界陷阱提醒与硬件指令细节**

1. **全 `-inf` 行陷阱**：若某一行全部真实输入本身就是 $-\infty$（例如注意力中某 Token 被 Causal/Padding Mask 全部屏蔽），则 `m = -inf`，此时 `row - m` 会触发 IEEE-754 未定义运算 `(-inf) - (-inf) = NaN`。生产级 Attention 内核（如 FlashAttention）通常在检测到 `m == -inf` 时显式归零输出。
2. **`tl.exp` 的硬件映射**：内核注释特别指出 “exponentiation in Triton is fast but approximate (i.e., think `__expf` in CUDA)”。在 NVIDIA GPU 上，Triton 将 `tl.exp(x)` 编译为基于特殊函数单元（SFU）的快速底数为 2 的指数指令序列：`mul.f32 r, x, 1.44269504`（即 $\log_2 e$）接 `ex2.approx.ftz.f32`，仅需极少指令周期，而非数十条指令的高精度多项式拟合，这也是 Triton 吞吐量微幅领先部分通用库实现的原因之一。
</div>

## 4. 持久内核调度与动态 Occupancy 计算

本教程相比早期版本最值得深挖的现代工程升级，在于采用了 **Persistent Kernel（持久内核）** + **编译期元数据探测（`warmup` + Occupancy 计算）** 的调度架构，而非简单的 `grid = (n_rows,)` 一行一个 CTA。

### 4.1 为什么采用持久行循环（Persistent Row-Striding）？

对比两种 Grid 组织方式：
- **朴素网格 `grid = (n_rows,)`**：若 $M = 4096$，向 GPU 硬件调度器提交 4096 个 CTA，每个 CTA 仅处理 1 行即退出。CTA 的启动/销毁、寄存器初始化和尾波量化（Wave Quantization）开销无法摊销，且循环体外部无法对相邻行做跨行软件流水线预取。
- **持久网格 `grid = (num_programs,)`**：仅启动恰好能填满全芯片所有 SM 驻留槽位的 $P = \min(\text{NUM\_SM} \times \text{occupancy},\; n_{\text{rows}})$ 个 Program。每个 Program 长期驻留在 SM 上，通过跨步循环依次消费多行：

```python
row_start = tl.program_id(0)
row_step = tl.num_programs(0)
for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
    ...
```

```text
假设 GPU 有 NUM_SM = 108 个 SM，单 SM 可驻留 occupancy = 2 个 CTA ⇒ P = 216 个持久 Program

SM 0   ┌─ Program   0 ──▶ 依次处理行:   0, 216, 432, 648, ...  (同时软件流水线预取下一行!)
       └─ Program   1 ──▶ 依次处理行:   1, 217, 433, 649, ...
SM 1   ┌─ Program   2 ──▶ 依次处理行:   2, 218, 434, 650, ...
       └─ Program   3 ──▶ 依次处理行:   3, 219, 435, 651, ...
 ...
SM 107 ┌─ Program 214 ──▶ 依次处理行: 214, 430, 646, 862, ...
       └─ Program 215 ──▶ 依次处理行: 215, 431, 647, 863, ...
```

这里最精妙的一笔在于 **`tl.range(..., num_stages=num_stages)`**：编译器会将循环体展开为多级软件流水线（Software Pipelining）。当 SM 正在对第 `row_idx` 行执行片上 `max / exp / sum / div` 计算时，异步访存指令（如 Ampere/Hopper 上的 `cp.async`）已经在后台将第 `row_idx + row_step` 行从 HBM 预取至 SMEM 缓冲区，用片上计算与写回延迟掩盖 HBM 读取延迟！这正是为什么在 `SIZE_SMEM > 200000`（如 Hopper 228 KB 共享内存）时将 `num_stages` 提升至 `4`，而在较小 SMEM 的老架构上回退至 `2`。

### 4.2 `warmup()` 预编译与跨架构 Occupancy 公式精解

为了让持久 Program 的总数精确匹配硬件物理上限，主机侧代码执行了如下三步探测流程：

1. **Ahead-of-Time 预编译探测**：
   ```python
   kernel = softmax_kernel.warmup(y, x, x.stride(0), y.stride(0), n_rows, n_cols,
                                  BLOCK_SIZE=BLOCK_SIZE, num_stages=num_stages,
                                  num_warps=num_warps, grid=(1, ))
   kernel._init_handles()
   n_regs = kernel.n_regs            # 编译后每线程消耗的 32-bit 寄存器数
   size_smem = kernel.metadata.shared # 编译后每个 CTA 消耗的共享内存字节数
   ```
   `warmup` 仅触发 Triton → MLIR → LLVM → PTX/CUBIN（或 AMDGPU HSACO）编译流程并加载设备句柄，**并不会真正启动 GPU 执行**，从而允许我们在启动前拿到编译器寄存器分配器给出的真实 `n_regs` 与 `size_smem`。

2. **受寄存器堆约束的占用率 $\text{occupancy}_{\text{reg}}$**：
   - **NVIDIA CUDA 路径**：每个 CTA 包含 `num_warps × WARP_SIZE` 个线程（`WARP_SIZE = 32`，`num_warps = 8` 即 256 线程），每个 CTA 总计占用 `n_regs × WARP_SIZE × num_warps` 个寄存器。因此单 SM（共 `NUM_REGS = 65536` 个 32-bit 寄存器）最多并发驻留：
     $$\text{occupancy}_{\text{reg, CUDA}} = \left\lfloor \frac{\text{NUM\_REGS}}{n_{\text{regs}} \times \text{WARP\_SIZE} \times \text{num\_warps}} \right\rfloor$$
   - **AMD HIP / CDNA3 路径**：CDNA 架构（`gfx90a` / `gfx940` / `gfx941` / `gfx942`）的向量寄存器（VGPR）分为**常规 VGPR 池**与**矩阵累加 AGPR 池**（各 256 个，单 Wave 合计上限 512 个；当不使用满 512 个时可灵活混用），驱动上报的 `NUM_REGS` 仅代表常规池，因此 `is_cdna()` 时需乘以 2 得到总可用向量寄存器池 `NUM_GPRS = NUM_REGS * 2`。再结合 CU（Compute Unit）最大并行 Wave 数 `max_num_waves = MAX_NUM_THREADS // WARP_SIZE`（CDNA 上 `WARP_SIZE = 64`）：
     $$\text{occupancy}_{\text{reg, HIP}} = \left\lfloor \frac{\min\!\left(\lfloor \text{NUM\_GPRS} / \text{WARP\_SIZE} / n_{\text{regs}} \rfloor,\; \text{max\_num\_waves}\right)}{\text{num\_warps}} \right\rfloor$$

3. **受共享内存约束的最终占用率与网格大小**：
   $$\text{occupancy} = \min\!\left(\text{occupancy}_{\text{reg}},\; \left\lfloor \frac{\text{SIZE\_SMEM}}{\text{size\_smem}} \right\rfloor\right), \qquad \text{num\_programs} = \min(\text{NUM\_SM} \times \text{occupancy},\; n_{\text{rows}})$$

<div class="callout" markdown="1">
**生产代码防雷提示：两个隐藏边界条件**

教程示例为了简洁省略了两处防御性检查，若将其直接移植到生产推理框架中务必补齐：
1. **除零风险（`size_smem == 0`）**：当 `BLOCK_SIZE` 很小且 `num_stages` 未分配共享内存时，编译器可能将整行完全放入寄存器而令 `size_smem == 0`，直接执行 `SIZE_SMEM // size_smem` 会抛出 `ZeroDivisionError`！工程中必须写作 `if size_smem > 0: occupancy = min(occupancy, SIZE_SMEM // size_smem)`。
2. **零占用风险（`occupancy == 0`）**：若 `BLOCK_SIZE` 极大导致单个 CTA 的寄存器或 SMEM 需求超过硬件上限，可能算出 `occupancy == 0`，进而 `grid = (0, 1, 1)` 启动失败。同时还应受限于 `max_threads_per_sm // (WARP_SIZE * num_warps)`（例如 Ampere/Hopper 每 SM 最多 2048 线程，8 Warp = 256 线程时最多 8 个 CTA，不能仅靠寄存器和 SMEM 估算而忽略线程槽位上限）。
</div>

## 5. 官方性能曲线深度解读

再次审视官方基准测试图（固定行数 $M = 4096$，数据类型 `FP32`，列宽 $N$ 以 128 为步长从 256 扫描至 12672）：

![Triton Fused Softmax（蓝线）、PyTorch 原生 torch.softmax（绿线）与朴素 naive_softmax（红线）在 M = 4096、FP32 下的有效带宽对比曲线](/assets/images/sphx_glr_02-fused-softmax_001.png)

用硬件微架构的视角对三条曲线做一次“性能法医分析”，可以清晰定位图中的**四个关键现象**：

1. **红线（`Naive Softmax`）在 ~360–380 GB/s 处水平封顶**：
   该测试卡的实测峰值有效带宽约为 1450–1500 GB/s（典型 NVIDIA A100 PCIe/SXM 带宽量级）。$1470 \div 370 \approx 3.97\times$，几乎分毫不差地印证了第 2 节推导出的 $(8MN + 4M) / 2MN \approx 4.0\times$ 理论带宽极限！
2. **蓝线（`Triton`）在 $N = 2048、4096、8192$ 右侧出现轻微锯齿状台阶回落**：
   注意 $N = 2048 \to 2176$、$N = 4096 \to 4224$、$N = 8192 \to 8320$ 处蓝线的微小下沉！这是因为 `BLOCK_SIZE = triton.next_power_of_2(N)` 刚好越过 2 的幂临界点，瞬间翻倍（如从 4096 跳变到 8192，或从 8192 跳变到 16384）：
   - 将近一半的片上寄存器/SMEM 被 `-inf` 填充槽位白白占据；
   - 线程内归约步数与寄存器消耗增加，可能触发 `occupancy` 下降一档；
   - 随着 $N$ 继续增大逼近下一个 2 的幂，有效数据占比从 $\sim 50\%$ 回升至 $100\%$，蓝线带宽也随之平滑爬升。
3. **绿线（`Torch`）出现多处剧烈断崖（$N > 2048$、$N \in [7300, 9200]$、$N > 12200$）**：
   PyTorch 底层 ATen `SoftMax.cu` 维护了多套手工特化的 CUDA 内核（如单 Warp Shuffle 版、单 Block 共享内存版、向量化 `float4` 版、以及多遍回退版）。当列宽 $N$ 跨越内部硬编码的启发式切换阈值（或非对齐尺寸导致无法启用向量化加载/最优 Block 维度）时，分发器落入次优内核，引发高达 20%–25% 的性能骤降。相比之下，Triton 仅用约 20 行 Python 代码就获得了全区间平滑稳定的近峰值性能。
4. **极小列宽区（$N < 1024$）蓝线略低于绿线**：
   当 $N = 256$ 时，本教程硬编码了 `num_warps = 8`（256 线程），每个线程仅分摊 1 个元素，跨 8 个 Warp 通过 SMEM 做 `tl.max` / `tl.sum` 归约的同步开销占比偏高；而 PyTorch 在小列宽下会切换到单 Warp（32 线程）纯寄存器 Warp Shuffle（`__shfl_xor_sync`）归约，零 SMEM 同步开销。在 Tutorial 03 中，我们将学习使用 `@triton.autotune` 按 $N$ 自动搜索最优 `num_warps` 来消除小尺寸劣势。

## 6. 架构边界：超长列宽 $N$ 下单块方案的失效与 Online Softmax

教程开篇就严格限定了本内核的适用前提：**“rows can fit in the GPU's SRAM”**。当遇到现代 LLM 的两大超长列宽场景时：
- **大词表分类头**：如 Llama-3 词表大小 $V = 128{,}256$，Qwen 词表 $V = 151{,}936$；
- **超长上下文注意力**：序列长度 $S = 65{,}536$ 甚至 $131{,}072$。

此时单行 `BLOCK_SIZE = triton.next_power_of_2(n_cols)` 会发生灾难性失效：
- 以 $N = 128{,}256$ 为例，`BLOCK_SIZE = 131072`。即使仅保留一份 FP32 `row` 张量，单行就需要 $131{,}072 \times 4\text{ B} = 512\text{ KB}$ 片上存储——这已经**超过单 SM 全部寄存器堆（256 KB）和全部共享内存（A100 164 KB / H100 228 KB）之和**！
- 编译器被迫将大量张量切片溢出（Register Spill）到 Local Memory（底层仍走 L1/L2/HBM），或者直接因为 `size_smem > SIZE_SMEM` 导致 `occupancy == 0` 崩溃。

### 如何突破单行 SRAM 上限？从多遍分块到 Online Softmax

当 $N$ 超出单块容量时，必须沿列方向以固定块大小 $B$（例如 `BLOCK_N = 1024` 或 `4096`，确保恒定驻留片上）切分为 $T = \lceil N / B \rceil$ 个 Tile 循环扫描：

| 策略 | 遍历 HBM 次数 | 总 HBM 访存量 | 核心机制 | 适用场景 |
| :--- | :---: | :---: | :--- | :--- |
| **单块全行驻留（本教程）** | 1 读 + 1 写 | **$2MN$** | 整行拉入片上寄存器/SRAM | $N \lesssim 16\text{K}$ 且不溢出的常规矩阵 |
| **朴素三遍分块（3-Pass）** | 3 读 + 1 写 | $4MN$ | Pass 1 求 $m$；Pass 2 求 $d$；Pass 3 写回 | 概念简单但浪费 1 遍读取 |
| **Online Softmax（2-Pass）** | **2 读 + 1 写** | **$3MN$** | **Pass 1 同时维护滚动 $(m, l)$**；Pass 2 写回 | 超长独立 Softmax（如大词表 Cross-Entropy） |
| **FlashAttention（1-Pass 融合）** | **1 读 + 1 写** | **不落盘 $S \times S$** | Online Softmax 直接与 $P V$ 矩阵乘融合重缩放 | Attention（见 Tutorial 06） |

**Online Softmax（Milakov & Gimelshein, 2018）**的核心递推公式允许我们在**单次扫描**中同时完成最大值 $m$ 与归一化分母 $l$ 的精确归约：维护全局运行状态 $(m_{\text{old}}, l_{\text{old}})$，初始化为 $(-\infty, 0)$。对每个列分块 $x^{(t)}$：

$$m_{\text{tile}} = \max_{k \in \text{tile}} x^{(t)}_k, \qquad m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$$

$$l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum_{k \in \text{tile}} e^{x^{(t)}_k - m_{\text{new}}}$$

用 Triton 伪代码勾勒其列分块核心循环（无论 $N$ 是 128K 还是 1M，片上占用始终锁定在固定 `BLOCK_N` 内）：

```python
# Pass 1: Online 同步计算整行的全局 (m, l)，仅需恒定 O(BLOCK_N) 片上内存
m = -float('inf')
l = 0.0
for col_start in range(0, n_cols, BLOCK_N):
    offs = col_start + tl.arange(0, BLOCK_N)
    mask = offs < n_cols
    x_tile = tl.load(row_start_ptr + offs, mask=mask, other=-float('inf'))
    m_tile = tl.max(x_tile, axis=0)
    m_new = tl.maximum(m, m_tile)
    l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x_tile - m_new), axis=0)
    m = m_new

# Pass 2: 已知精确全局 m 和 l，逐块重新读取、归一化并写回
for col_start in range(0, n_cols, BLOCK_N):
    offs = col_start + tl.arange(0, BLOCK_N)
    mask = offs < n_cols
    x_tile = tl.load(row_start_ptr + offs, mask=mask, other=-float('inf'))
    out_tile = tl.exp(x_tile - m) / l
    tl.store(output_row_start_ptr + offs, out_tile, mask=mask)
```

这正是我们将在 **Tutorial 06（Fused FlashAttention）** 中将整个 $Q K^\top \to \text{Softmax} \to \times V$ 彻底融合进单遍 SRAM 流水线的数学基石。

## 7. 深度推导与工程自测题

{% details 自测题 1：HBM 流量、Roofline 延迟与算术强度精确计算 %}
**题目**：设有一张 BF16（2 字节/元素）张量 $X \in \mathbb{R}^{8192 \times 4096}$，运行在 NVIDIA H100 SXM（HBM3 峰值带宽 $3350\text{ GB/s}$，FP32 Vector 峰值算力 $67\text{ TFLOP/s}$）上。假设有效带宽可达峰值的 85%（$2847.5\text{ GB/s}$）：
1. 分别计算 `naive_softmax` 与 Triton Fused Softmax 的总 HBM 读写字节数与理论加速比；
2. 估算两者在 H100 上的理论执行延迟（单位：$\mu\text{s}$）；
3. 核验融合后 Softmax 的算术强度，定量证明它仍远低于 H100 的计算/访存平衡点（Ridge Point）。

**参考解答**：

1. **HBM 流量与加速比**：
   - 元素总数 $MN = 8192 \times 4096 = 33{,}554{,}432$（$2^{25}$），每元素 $b = 2\text{ B}$。
   - **朴素实现**：
     $$\text{Bytes}_{\text{naive}} = (8MN + 4M) \times 2 = (8 \times 33{,}554{,}432 + 4 \times 8192) \times 2 = 536{,}936{,}448\text{ B} \approx 536.94\text{ MB}$$
   - **Triton 融合实现**：
     $$\text{Bytes}_{\text{fused}} = 2MN \times 2 = 134{,}217{,}728\text{ B} \approx 134.22\text{ MB}$$
   - **理论加速比**：
     $$\frac{8MN + 4M}{2MN} = 4 + \frac{2}{4096} \approx 4.0005\times$$

2. **理论延迟估算（按 85% 有效带宽 $2847.5\text{ GB/s}$）**：
   - `naive_softmax`：$\frac{536.94 \times 10^6}{2847.5 \times 10^9} \approx 188.6\ \mu\text{s}$
   - Triton Fused Softmax：$\frac{134.22 \times 10^6}{2847.5 \times 10^9} \approx 47.1\ \mu\text{s}$

3. **算术强度与 Roofline 判定**：
   - Softmax 浮点计算量约 $5MN \approx 1.678 \times 10^8$ FLOPs。
   - 融合后算术强度：$\text{AI}_{\text{fused}} = \frac{5MN}{4MN} = 1.25\ \text{FLOP/Byte}$。
   - H100 SXM 的 FP32 标量算术强度拐点：$\text{Ridge}_{\text{FP32}} = \frac{67\text{ TFLOP/s}}{3.35\text{ TB/s}} = 20.0\ \text{FLOP/Byte}$。
   - 由于 $1.25 \ll 20.0$，即使融合完成后，硬件计算单元利用率也仅约 $\frac{1.25}{20.0} = 6.25\%$，仍绝对受限于显存带宽（Memory-Bound），任何纯计算微调（如减少 1 条算术指令）都无法突破 HBM 带宽天花板。
{% enddetails %}

{% details 自测题 2：持久网格 Occupancy 计算与生产代码 Bug 诊断 %}
**题目**：在 NVIDIA A100 SXM（`NUM_SM = 108`，`NUM_REGS = 65536`，`SIZE_SMEM = 167936` B，`WARP_SIZE = 32`）上运行本教程的 `softmax(x)`，输入形状为 $M = 4096, N = 3000$（`num_warps = 8`）。假设 `warmup` 后测得 `n_regs = 64`、`size_smem = 49152` B：
1. 计算 `BLOCK_SIZE`、`occupancy`、`num_programs` 以及每个持久 Program 处理的行数；
2. 如果某个极小列宽（如 $N = 64$）下编译器把所有数据放进寄存器，导致 `size_smem = 0`，本教程第 168 行代码会发生什么？应如何修复？
3. 如果某内核因寄存器极少且 `size_smem` 极小，算得 `occupancy = 16`，但在 A100 上单 SM 最多仅支持 2048 线程（即 `num_warps = 8` 时物理最多驻留 8 个 CTA），多启动的 CTA 会带来什么后果？

**参考解答**：

1. **逐项计算**：
   - `BLOCK_SIZE = triton.next_power_of_2(3000) = 4096`。
   - 寄存器限制占用率：
     $$\text{occupancy}_{\text{reg}} = \left\lfloor \frac{65536}{64 \times 32 \times 8} \right\rfloor = \left\lfloor \frac{65536}{16384} \right\rfloor = 4$$
   - 共享内存限制占用率：
     $$\text{occupancy}_{\text{smem}} = \left\lfloor \frac{167936}{49152} \right\rfloor = 3$$
   - 综合占用率：`occupancy = min(4, 3) = 3`（此时受共享内存瓶颈限制）。
   - 持久 Program 总数：`num_programs = min(108 * 3, 4096) = 324`。
   - 每个 Program 处理的行数：$\lfloor 4096 / 324 \rfloor = 12$，余数 $4096 - 12 \times 324 = 208$。即前 208 个 Program 各处理 **13 行**，后 116 个 Program 各处理 **12 行**。

2. **`size_smem == 0` 故障诊断与修复**：
   - 教程第 168 行 `occupancy = min(occupancy, SIZE_SMEM // size_smem)` 会直接触发 `ZeroDivisionError: integer division or modulo by zero`！
   - 修复方法：
     ```python
     if size_smem > 0:
         occupancy = min(occupancy, SIZE_SMEM // size_smem)
     ```

3. **忽略 `max_threads_per_sm` 导致超额启动的后果**：
   - 当 `num_programs = 108 × 16 = 1728` 而全芯片实际并发容量仅 `108 × 8 = 864` 时，硬件调度器只能先调度前 864 个 CTA 驻留 SM，后 864 个 CTA 被阻塞在排队队列中，直到第一波 CTA 执行完所有循环退出后才能上线。这相当于把原本 1 波持久循环强行拆成 2 波（产生额外的 CTA 上下文切换与尾波不均衡），并削弱了每个 CTA 内部 `tl.range` 软件流水线的摊销收益。生产代码中（CUDA 路径也应像 HIP 路径一样）加入 `max_ctas_by_threads = properties["max_threads_per_sm"] // (WARP_SIZE * num_warps)` 截断。
{% enddetails %}

{% details 自测题 3：Online Softmax 数学等价性证明与超长词表溢出核算 %}
**题目**：
1. 设整行向量 $x$ 被切分为两个连续分块 $x^{(1)}$ 与 $x^{(2)}$，其局部最大值为 $m_1, m_2$，局部未归一化指数和为 $d_1 = \sum_{k \in \text{tile 1}} e^{x_k - m_1}$ 与 $d_2 = \sum_{k \in \text{tile 2}} e^{x_k - m_2}$。严格证明 Online Softmax 递推公式
   $$m_{\text{new}} = \max(m_1, m_2), \qquad l_{\text{new}} = d_1 \cdot e^{m_1 - m_{\text{new}}} + \sum_{k \in \text{tile 2}} e^{x_k - m_{\text{new}}}$$
   与全局 Safe Softmax 分母完全等价，且中间过程不会发生任何指数上溢。
2. 对 Llama-3 词表维度 $N = 128{,}256$（FP32 输入），计算本教程单块内核所需的 `BLOCK_SIZE` 与单行数据最小字节数，说明为何必须切换到分块 Online Softmax。

**参考解答**：

1. **严格数学证明**：
   - 由最大值的结合律，$m_{\text{new}} = \max(m_1, m_2) = \max\!\left(\max_{k \in \text{tile 1}} x_k,\; \max_{k \in \text{tile 2}} x_k\right) = m_{\text{global}}$。
   - 将 $d_1$ 的定义代入 $l_{\text{new}}$：
     $$\begin{aligned}
     l_{\text{new}} &= \left(\sum_{k \in \text{tile 1}} e^{x_k - m_1}\right) \cdot e^{m_1 - m_{\text{new}}} + \sum_{k \in \text{tile 2}} e^{x_k - m_{\text{new}}} \\
     &= \sum_{k \in \text{tile 1}} e^{(x_k - m_1) + (m_1 - m_{\text{new}})} + \sum_{k \in \text{tile 2}} e^{x_k - m_{\text{new}}} \\
     &= \sum_{k \in \text{tile 1}} e^{x_k - m_{\text{global}}} + \sum_{k \in \text{tile 2}} e^{x_k - m_{\text{global}}} \\
     &= \sum_{k=1}^{N} e^{x_k - m_{\text{global}}}
     \end{aligned}$$
   - **无上溢证明**：因为 $m_{\text{new}} = \max(m_1, m_2) \ge m_1$，所以重缩放指数 $m_1 - m_{\text{new}} \le 0 \implies e^{m_1 - m_{\text{new}}} \in (0, 1]$；同时对 tile 2 中任意元素有 $x_k \le m_2 \le m_{\text{new}} \implies x_k - m_{\text{new}} \le 0 \implies e^{x_k - m_{\text{new}}} \in (0, 1]$。所有指数项均严格落在 $(0, 1]$ 区间内，绝无上溢风险。数学归纳法即可直接推广至任意 $T$ 个分块。

2. **Llama-3 超长词表溢出核算**：
   - `BLOCK_SIZE = triton.next_power_of_2(128256) = 131072`（$2^{17}$）。
   - 仅存储单份 FP32 的 `row` 向量就需要 $131{,}072 \times 4\text{ B} = 524{,}288\text{ B} = 512\text{ KB}$。
   - 若进一步考虑 `num_stages = 4` 的多级流水线缓冲，理论 SMEM 需求飙升至 $512\text{ KB} \times 4 = 2\text{ MB}$，而即便 NVIDIA H100/B200 单 SM 的全部共享内存上限也仅为 $228\text{ KB}$，寄存器堆总容量也仅为 $256\text{ KB}$！因此单块驻留方案在物理上完全不可行，必须采用固定分块（如 `BLOCK_N = 4096`，单块仅 16 KB）的 Online Softmax（或在训练阶段进一步融合为 Fused Linear Cross-Entropy，连 Logits 矩阵本身都避免完整落盘）。
{% enddetails %}
