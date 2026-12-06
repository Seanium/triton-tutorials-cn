本精学指南深入拆解 Triton Tutorial 10 背后的 **NVIDIA Blackwell 第五代张量核（`tcgen05.mma.scaled`）** 与 **AMD CDNA4 缩放矩阵核（Scaled MFMA）** 硬件微架构机制。你将系统掌握微缩放浮点格式的比特级编码、有效比特率与 Roofline 算术强度拐点推导、Blackwell **5D 缩放因子重排布局** 与 **TMEM 数据通路** 的精确映射，以及 `tl.dot_scaled` 混合精度与 TMEM 容量预算的工程排错法则。

## 为什么需要硬件级块缩放（Microscaling）？

在 Hopper（SM90）时代，FP8 矩阵乘法通常采用 **Per-Tensor（逐张量）** 或 **Per-Channel（逐通道）** 静态/动态缩放：整个矩阵或整行共享单一 FP32 缩放因子，并在矩阵乘完成后于寄存器或 Epilogue 中乘回。然而，当大语言模型进一步向 **FP4（4-bit 浮点）** 演进时，传统粗粒度缩放彻底失效：

1. **动态范围坍塌**：4-bit 浮点 `E2M1` 仅有 16 个离散数值，最大有限值为 $6.0$，最小正规正数为 $1.0$（次正规数 $0.5$）。只要一行 4096 个激活值中出现一个离群值（Outlier），逐行缩放就会把其余 99% 的正常值全部压缩至 $0$。
2. **软件反量化瓶颈**：若在软件层将每 16 或 32 个 FP4 元素先用 CUDA Core 解包、反量化为 FP16/BF16 再喂给 Tensor Core，则会触发严重的指令吞吐瓶颈（FP4→FP16 转换与缩放乘法消耗大量 ALU 周期），且无法享受 FP4 Tensor Core 相比 FP8 翻倍的原生算力。

**块缩放矩阵乘法（Block-Scaled Matmul）** 将细粒度反量化下沉至张量核硬件乘加单元内部：硬件指令在执行点积累加的同时，沿 $K$ 维每 $\text{VEC\_SIZE} \in \{16, 32\}$ 个元素自动应用一次独立的 8-bit 缩放因子：

$$
C_{m, n} = \sum_{g = 0}^{K / V - 1} \left( s^{(A)}_{m, g} \cdot s^{(B)}_{n, g} \right) \sum_{t = 0}^{V - 1} A_{m,\, gV + t} \cdot B_{n,\, gV + t}
$$

其中 $V = \text{VEC\_SIZE}$，$A_{m, k}$ 与 $B_{n, k}$ 为极低比特浮点（4-bit 或 8-bit），$s^{(A)}_{m, g}, s^{(B)}_{n, g}$ 为对应的 8-bit 块缩放因子，外层累加器在硬件内部以高精度（FP32）维护。

<div class="callout" markdown="1">
**在完整课程技术栈中的位置**：Tutorial 10 是高层 Triton（`tl.dot_scaled`）通往底层 Gluon Blackwell 极限优化的桥梁。本篇通过 `TensorDescriptor` 5D TMA 描述符与 `.reshape().trans().reshape()` 让 Triton 编译器自动合成 `tcgen05.cp`（SMEM→TMEM）与 `tcgen05.mma.scaled`；在后续 **Gluon 10（`tcgen05.cp`）** 与 **Gluon 11（`tcgen05.mma.scaled`）** 中，你将显式手写这两个硬件原语及其 `mbarrier` 异步流水线。
</div>

---

## 比特级格式规范全景对比：MXFP8、MXFP4 与 NVFP4

当前行业内主流的两大硬件微缩放体系是 **OCP Microscaling（MX）标准**（`MXFP8` / `MXFP4`，NVIDIA Blackwell 与 AMD CDNA4 均支持）以及 **NVIDIA 专有 NVFP4 格式**（Blackwell 原生加速）。

### 核心规格与比特级对比表

| 维度 / 特性 | **MXFP8**（OCP 标准） | **MXFP4**（OCP 标准） | **NVFP4**（NVIDIA 规范） | **Mixed（W4A8）** | **FP16 / BF16 基线** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **数据元素格式** | `E4M3` 或 `E5M2`（8 bit） | `E2M1`（4 bit，2 元素打包入 1 个 `uint8`） | `E2M1`（4 bit，2 元素打包入 1 个 `uint8`） | LHS: `E4M3`；RHS: `E2M1` | `E5M10` / `E8M7`（16 bit） |
| **每字节元素数** | `1`（`ELEM_PER_BYTE = 1`） | `2`（`ELEM_PER_BYTE = 2`） | `2`（`ELEM_PER_BYTE = 2`） | `A: 1`, `B: 2` | `0.5`（2 B/elem） |
| **块缩放粒度 (`VEC_SIZE`)** | **32** 元素 / 缩放因子 | **32** 元素 / 缩放因子 | **16** 元素 / 缩放因子 | **32** 元素 / 缩放因子 | 无块缩放 |
| **块缩放因子格式** | `UE8M0`（8 bit 无符号纯指数） | `UE8M0`（8 bit 无符号纯指数） | `E4M3`（8 bit FP8，含 3 bit 尾数） | `UE8M0`（8 bit 无符号纯指数） | 无 |
| **二级全局缩放** | 无 | 无 | **Per-Tensor FP32 全局缩放**（Epilogue 融合） | 无 | 无 |
| **有效比特率** | **$8.25\text{ bits/param}$** | **$4.25\text{ bits/param}$** | **$4.50\text{ bits/param}$** | **A: 8.25 / B: 4.25 bits** | **$16.0\text{ bits/param}$** |
| **相对 FP16 带宽压缩比** | $1.94\times$ | $3.76\times$ | $3.56\times$ | 权重 $3.76\times$ / 激活 $1.94\times$ | $1.00\times$ |
| **教程默认 Tile (`M×N×K`)** | `128 × 256 × 128` | `128 × 256 × 256` | `128 × 256 × 256` | `128 × 256 × 128` | — |
| **硬件加速平台** | NVIDIA SM100+ | NVIDIA SM100+ / AMD CDNA4 | NVIDIA SM100+ | NVIDIA SM100+ | 全系列 Tensor Core |

### 关键低比特编码的数学细节

#### 1. FP4 `E2M1` 的 16 个精确离散值与字节打包

`E2M1` 由 1 位符号位 $s$、2 位指数位 $e$（偏置 $\text{bias} = 1$）与 1 位尾数位 $m$ 组成。为了榨干全部 4 bit 的表示空间，**`E2M1` 不设 `Inf` 与 `NaN` 编码**：

- 当 $e = 0$（次正规数 / 零）：$(-1)^s \times 2^{1 - 1} \times (0 + m \cdot 2^{-1}) = (-1)^s \times 0.5 m \in \{0,\; \pm 0.5\}$；
- 当 $e \in \{1, 2, 3\}$（正规数）：$(-1)^s \times 2^{e - 1} \times (1 + 0.5 m)$。

完整 16 个可表示实数集合为：

$$
\mathcal{V}_{\text{E2M1}} = \left\{0,\; \pm 0.5,\; \pm 1.0,\; \pm 1.5,\; \pm 2.0,\; \pm 3.0,\; \pm 4.0,\; \pm 6.0\right\}
$$

由于现代 GPU 内存的最小可寻址粒度是字节（8 bit），每两个沿连续维度（即归约轴 $K$）相邻的 `E2M1` 元素被紧致打包进 1 个 `uint8` 容器：

```text
uint8 byte[k // 2] = [ bit7  bit6  bit5  bit4 | bit3  bit2  bit1  bit0 ]
                     |<-  高半字节 (elem 2k+1) ->|<- 低半字节 (elem 2k) ->|
```

因此逻辑维度为 `(M, K)` 的 FP4 矩阵在物理显存中的张量形状为 `(M, K // 2)`，元素类型为 `uint8`。

#### 2. `UE8M0`（MX 块缩放因子） vs `E4M3 + FP32 Global Scale`（NVFP4 两级缩放）

- **`UE8M0`（Unsigned 8-bit Exponent-Only）**：无符号位、8 位指数（$\text{bias} = 127$）、0 位尾数。对于 $E \in \{0, 1, \dots, 254\}$，表示精确的 2 的幂次：
  $$
  s_{\text{UE8M0}}(E) = 2^{E - 127} \in \left[2^{-127},\; 2^{127}\right]
  $$
  $E = 255$ 保留为 `NaN`。其硬件优势是乘以缩放因子等价于纯粹的指数加法，动态范围与 FP32 指数域完全一致；但其工程短板在于**量化台阶高达 $2\times$**：若某 32 元素块的最大绝对值为 $6.1$，被迫向上取整到下一个 2 的幂次缩放因子，会导致整个块丢失接近一半的表示精度。
- **`NVFP4` 的双重精度红利**：
  1. **块粒度减半（$V = 32 \to 16$）**：单个离群值仅影响 16 个相邻元素，显著降低块内动态范围跨度；
  2. **带尾数的 `E4M3` 块缩放 + Per-Tensor FP32 全局缩放**：`E4M3`（$\text{bias}=7$，最大有限值 $448.0$）拥有 3 位尾数，每个 2 倍区间内提供 **8 级精细刻度**（步进 $12.5\%$ 而非 $100\%$），彻底消除了 2 的幂次舍入浪费。但由于 `E4M3` 的动态范围（最小正规数 $2^{-6} \approx 0.0156$，最大 $448.0$）远窄于 `UE8M0`（$[2^{-127}, 2^{127}]$），完整 NVFP4 规范引入**二级缩放（Two-Level Scaling）**：
     - 先用单个 **Per-Tensor FP32 全局缩放因子** $S_{\text{global}} = \frac{\max(|X|)}{448.0 \times 6.0}$ 将整个张量映射到 `E4M3 × E2M1` 的满量程窗口 $[0, 2688]$；
     - 再对每个 16 元素微块计算精细的 `E4M3` 块缩放因子 $s_{\text{block}} = \text{round}_{\text{E4M3}}\!\left(\frac{\max(|X_{\text{block}}|)}{6.0 \cdot S_{\text{global}}}\right)$；
     - 在矩阵乘内部，硬件 `tcgen05.mma.scaled` 完成块级 `E4M3` 缩放累加，最后在 Epilogue 写出前仅需一次标量乘法 $C = (S_{\text{global}, A} \cdot S_{\text{global}, B}) \cdot C_{\text{acc}}$ 即可恢复真实量纲（Tutorial 10 聚焦于内层硬件 `tl.dot_scaled` 块缩放计算，故直接将块缩放初始化在 $(0, 1]$ 区间内验证；生产部署只需在 `c_desc.store` 前乘上标量 `global_scale`）。

---

## 有效比特率推导与 Blackwell Roofline 吞吐跃迁

### 精确有效比特率（Effective Bits per Parameter）

将块缩放因子（与可选的全局缩放因子）分摊到每个数据元素上，可得精确存储开销：

$$
\text{bits}_{\text{eff}}(\text{MXFP4}) = 4 + \frac{8}{32} = 4.25\;\text{bits/param} \quad (0.53125\;\text{B/elem})
$$

$$
\text{bits}_{\text{eff}}(\text{NVFP4}) = 4 + \frac{8}{16} + \frac{32}{M \cdot K} \approx 4.50\;\text{bits/param} \quad (0.5625\;\text{B/elem})
$$

$$
\text{bits}_{\text{eff}}(\text{MXFP8}) = 8 + \frac{8}{32} = 8.25\;\text{bits/param} \quad (1.03125\;\text{B/elem})
$$

### Blackwell B200 Roofline 拐点与 Tile 算术强度分析

NVIDIA Blackwell B200 SXM 在稠密计算（Dense，非 2:4 稀疏）下的峰值吞吐随精度呈倍增跃迁，而 HBM3e 显存带宽固定为 $\approx 8.0\;\text{TB/s}$。由此可得各精度下的硬件 **Roofline 脊点（Ridge Point）** $I^* = \text{Peak FLOP/s} / \text{BW}_{\text{HBM}}$：

| 计算精度 | B200 稠密峰值算力（参考） | HBM3e 带宽 | Roofline 脊点 $I^*$ | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **FP16 / BF16** | $\approx 2.25\;\text{PFLOPS}$ | $8.0\;\text{TB/s}$ | **$281.3\;\text{FLOPs/B}$** | 传统大模型训练/推理基线 |
| **MXFP8 (`E4M3`)** | $\approx 4.50\;\text{PFLOPS}$ | $8.0\;\text{TB/s}$ | **$562.5\;\text{FLOPs/B}$** | 算力 $2\times$，数据体积 $\approx 0.52\times$ |
| **MXFP4 / NVFP4 (`E2M1`)** | $\approx 9.00\;\text{PFLOPS}$ | $8.0\;\text{TB/s}$ | **$1125.0\;\text{FLOPs/B}$** | 算力 $4\times$，数据体积 $\approx 0.27\times$ |

**关键硬件洞察**：当峰值算力飙升至 $9\;\text{PFLOPS}$、脊点飙升至 **$1125\;\text{FLOPs/B}$** 时，单靠旧有的 FP16 分块尺寸已极易陷入显存带宽受限。我们来精确计算 Tutorial 10 所采用的 `BLOCK_M = 128, BLOCK_N = 256` 在单次 $K$-Tile 迭代上的片上数据复用算术强度（假设单个 CTA 的 $A, B$ 均从 HBM/L2 拉取，忽略写回 $C$ 均摊）：

对于每个 $(B_M, B_N, B_K)$ 子块，计算量为 $2 B_M B_N B_K$ FLOPs，读取总字节数为 $(B_M B_K + B_N B_K) \cdot b_{\text{eff}}$：

$$
\text{AI}_{\text{tile}} = \frac{2 B_M B_N B_K}{(B_M + B_N) B_K \cdot b_{\text{eff}}} = \frac{2 B_M B_N}{(B_M + B_N) \cdot b_{\text{eff}}}
$$

代入 $B_M = 128,\; B_N = 256$（几何因子 $\frac{2 \times 128 \times 256}{384} = 170.67$）：

- **FP16**（$b_{\text{eff}} = 2.0\;\text{B}$）：$\text{AI}_{\text{tile}} = 170.67 / 2.0 = 85.3\;\text{FLOPs/B}$（仅靠单 CTA 复用远低于 $281$，高度依赖 L2 跨 CTA 复用）；
- **MXFP8**（$b_{\text{eff}} = 1.03125\;\text{B}$）：$\text{AI}_{\text{tile}} = 170.67 / 1.03125 = 165.5\;\text{FLOPs/B}$；
- **NVFP4**（$b_{\text{eff}} = 0.5625\;\text{B}$）：$\text{AI}_{\text{tile}} = 170.67 / 0.5625 = 303.4\;\text{FLOPs/B}$；
- **MXFP4**（$b_{\text{eff}} = 0.53125\;\text{B}$）：$\text{AI}_{\text{tile}} = 170.67 / 0.53125 = 321.3\;\text{FLOPs/B}$。

而在完整矩阵规模 $M = N = 8192$（全局数据均摊）下，FP4 的全局算术强度为：

$$
\text{AI}_{\text{global}}(\text{NVFP4}) = \frac{2 M N K}{(M K + N K)\cdot 0.5625 + 2 M N} \xrightarrow{K=8192} \frac{2 \times 8192^3}{2 \times 8192^2 \times 0.5625 + 2 \times 8192^2} \approx \frac{8192}{0.5625 + 0.00024} \approx 7280\;\text{FLOPs/B} \gg 1125
$$

即便在较小 $K$ 或较瘦矩阵（Small Batch LLM Decode / Prefill）下，由于低比特压缩将每元素字节数缩减了 $3.56\times \sim 3.76\times$，**算术强度同步放大了近 $3.7\times$**，正好抵消了 $4\times$ 的算力脊点抬升！同时，Tutorial 10 将 FP4 的 `BLOCK_K` 从 `128` 翻倍至 `256`（`BLOCK_K = 256 if "fp4" in block_scale_type else 128`），使得单个 $A$ 分块的字节宽 `BLOCK_K // ELEM_PER_BYTE_A` 恒定保持在 **128 字节**，完美匹配 TMA 128B 缓存行与 `tcgen05` 单次指令吞吐。

---

## 核心难点拆解：Blackwell 5D 缩放因子重排布局与 TMEM 数据通路

理解 Tutorial 10 最大的门槛，在于这两行看似神秘的代码：

```python
# 主机端构造 5D TMA 描述符
a_scale_shape = [M // 128, K // VEC_SIZE // 4, 32, 16]
a_scale_block_shape = [1, rep_m, rep_k, 2, 256]
a_scale = a_scale.reshape(1, a_scale_shape[0], a_scale.shape[1], 2, 256)

# 核函数内逻辑反重排
scale_a = a_scale_desc.load([0, offs_scale_m, offs_scale_k, 0, 0])
scale_a = scale_a.reshape(rep_m, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // VEC_SIZE)
```

下面我们从 Blackwell **TMEM 硬件拓扑** 出发，一步步完成严格的数学推导。

### 第一步：为什么最小原子瓦片是 `128 × 4`（512 字节）？

在 Blackwell（SM100）架构中，每个 SM 配备一块 **256 KB 专用张量内存（Tensor Memory, TMEM）**，其物理结构是一个二维阵列：

- **纵轴（Rows / Lanes）**：固定 **128 行**，划分为 **4 个 Warp 分区（Datapath Slices $q \in \{0, 1, 2, 3\}$） × 每分区 32 个 Lane（$r \in \{0, \dots, 31\}$）**；
- **横轴（Columns）**：**512 列**，每个存储单元为 **32-bit（4 字节）**。
- 总容量：$128 \times 512 \times 4\;\text{Bytes} = 262,144\;\text{Bytes} = 256\;\text{KB}$。

执行块缩放指令 `tcgen05.mma.scaled` 时，不仅累加器驻留在 TMEM 中，**缩放因子 `scale_a` 和 `scale_b` 也必须经由 `tcgen05.cp` 从 SMEM 搬运到 TMEM**，才能被张量核硬件以零周期停顿直接读取。硬件 `tcgen05.mma` 缩放因子布局（PTX 规范中的 `tcgen05-mma-scale-factor-a-layout-1x`）要求：

1. **沿 $M$（或 $N$）轴**：每次覆盖完整的一组 **128 行**（恰好铺满 TMEM 的 4 个 Warp 分区 × 32 Lane）；
2. **沿缩放 $K_s$ 轴**：每个 32-bit TMEM 单元打包 **4 个连续的 8-bit 缩放因子**（$4 \times 8\;\text{bit} = 32\;\text{bit}$，记索引 $c \in \{0, 1, 2, 3\}$），覆盖 $4 \times \text{VEC\_SIZE}$ 个原始矩阵元素（NVFP4 为 64 元素，MXFP4/MXFP8 为 128 元素）。

因此，硬件消费缩放因子的最小原子瓦片（Atomic Scale Tile）尺寸是 **$128\;\text{行} \times 4\;\text{个缩放因子} = 512\;\text{字节}$**。

### 第二步：精确的 2D ↔ 5D 坐标双射推导

设线性逻辑缩放张量 $S_{\text{2D}}$ 的形状为 $(M,\; K_s)$，其中 $K_s = K / \text{VEC\_SIZE}$，且 $M$ 是 $128$ 的倍数、$K_s$ 是 $4$ 的倍数。任一逻辑坐标 $(m, k_s)$ 唯一分解为五个整数坐标：

$$
\begin{aligned}
b_m &= \lfloor m / 128 \rfloor \in [0,\; M/128), & q &= \lfloor (m \bmod 128) / 32 \rfloor \in \{0,1,2,3\}, & r &= m \bmod 32 \in \{0,\dots,31\} \\
b_k &= \lfloor k_s / 4 \rfloor \in [0,\; K_s/4), & c &= k_s \bmod 4 \in \{0,1,2,3\}
\end{aligned}
$$

反过来，重构逻辑坐标的公式为：

$$
m = 128\,b_m + 32\,q + r, \qquad k_s = 4\,b_k + c
$$

如果按朴素行主序存储，同一 Lane $r$ 在 4 个 Warp 分区（行 $r,\; r+32,\; r+64,\; r+96$）对应的 4 个 32-bit 缩放字在内存中相距 $32 \times K_s$ 字节——当 `tcgen05.cp` 需要一次拉取 128 行 × 4 字节喂入 TMEM 时，会出现严重的跨行离散访存与 SMEM Bank Conflict。

Blackwell 的 **5D Swizzled Layout** 将上述五维按 $(b_m,\; b_k,\; r,\; q,\; c)$ 的顺序在内存中线性排布，形状记为：

$$
S_{\text{5D}} \in \mathbb{U}_8^{\,\left[\frac{M}{128},\;\; \frac{K}{4 \cdot \text{VEC\_SIZE}},\;\; 32,\;\; 4,\;\; 4\right]}
$$

在单个 `128 × 4`（512 字节）原子块内部，坐标 $(r, q, c)$ 的线性字节偏移为：

$$
\text{offset}_{\text{512B}}(r, q, c) = 16\,r + 4\,q + c \in [0,\; 511]
$$

**看这个偏移公式的精妙之处**：对于任意固定 Lane $r \in \{0,\dots,31\}$，四个 Warp 分区（$q = 0,1,2,3$）各自所需的 4 字节缩放字（$c = 0,1,2,3$）被**严丝合缝地紧邻拼成一段 16 字节（128-bit）连续记录**！32 个 Lane 连续排列恰好构成 $32 \times 16 = 512$ 字节的零空洞内存块，正好与 `tcgen05.cp.32x128b.warpx4` 硬件拷贝指令的数据通路 1:1 咬合！

### 第三步：ASCII 可视化——从 2D 逻辑布局到 5D TMEM 物理布局

```text
[1] 逻辑 2D 缩放瓦片 (128 行 × 4 列 = 512 字节，覆盖 128 × (4·VEC_SIZE) 元素)
    列 c:        c=0   c=1   c=2   c=3
    -----------------------------------
    Warp q=0  r=0  | s(0,0)  s(0,1)  s(0,2)  s(0,3)  |  <-- 32 行 (m = 0..31)
              ...
              r=31 | s(31,0) s(31,1) s(31,2) s(31,3) |
    -----------------------------------
    Warp q=1  r=0  | s(32,0) s(32,1) s(32,2) s(32,3) |  <-- 32 行 (m = 32..63)
              ...
    -----------------------------------
    Warp q=2  r=0  | s(64,0) s(64,1) s(64,2) s(64,3) |  <-- 32 行 (m = 64..95)
              ...
    -----------------------------------
    Warp q=3  r=0  | s(96,0) s(96,1) s(96,2) s(96,3) |  <-- 32 行 (m = 96..127)
              ...
              r=31 | s(127,0)...             s(127,3)|

                         ||  5D Swizzle 重排: (q, r, c) -> (r, q, c)
                         vv

[2] 物理 5D 瓦片内存排布 (shape = [32, 4, 4] = [32, 16] = 512 Bytes)
    字节地址   |<- q=0 (4B) ->|<- q=1 (4B) ->|<- q=2 (4B) ->|<- q=3 (4B) ->|
    -----------+--------------+--------------+--------------+--------------+
    Lane r=0   | row 0  [0..3]| row 32 [0..3]| row 64 [0..3]| row 96 [0..3]|  <- 16 B (Offset 0..15)
    Lane r=1   | row 1  [0..3]| row 33 [0..3]| row 65 [0..3]| row 97 [0..3]|  <- 16 B (Offset 16..31)
      ...      |     ...      |     ...      |     ...      |     ...      |
    Lane r=15  | row 15 [0..3]| row 47 [0..3]| row 79 [0..3]| row 111[0..3]|  <- 16 B (Offset 240..255)
    ===========+==============+==============+==============+==============+  <-- 256B 分界线 (TMA 维度 0)
    Lane r=16  | row 16 [0..3]| row 48 [0..3]| row 80 [0..3]| row 112[0..3]|  <- 16 B (Offset 256..271)
      ...      |     ...      |     ...      |     ...      |     ...      |
    Lane r=31  | row 31 [0..3]| row 63 [0..3]| row 95 [0..3]| row 127[0..3]|  <- 16 B (Offset 496..511)
    -----------+--------------+--------------+--------------+--------------+  <-- 256B 分界线 (TMA 维度 1)

                         ||  5D TMA 描述符视角: [1, rep_m, rep_k, 2, 256]
                         vv  2 × 256B 宽总线突发传输 -> SMEM -> tcgen05.cp -> TMEM (128 行 × 1 列 32b)
```

### 第四步：验证核函数内的逻辑反重排与零开销编译折叠

核函数中对加载出的 `scale_a` 执行了三步链式操作：

```python
scale_a = scale_a.reshape(rep_m, rep_k, 32, 4, 4) \
                 .trans(0, 3, 2, 1, 4) \
                 .reshape(BLOCK_M, BLOCK_K // VEC_SIZE)
```

逐维追踪索引置换：

1. **初始 5D TMA 载荷**：形状 `(1, rep_m, rep_k, 2, 256)`，物理字节按 `(b_m, b_k, r, q, c)` 连续排列；
2. **`.reshape(rep_m, rep_k, 32, 4, 4)`**：仅修改张量元数据（零数据搬运），恢复出五维轴 `(0: b_m, 1: b_k, 2: r, 3: q, 4: c)`；
3. **`.trans(0, 3, 2, 1, 4)`**：将轴重排为 `(0: b_m, 3: q, 2: r, 1: b_k, 4: c)`，对应维度大小 `(rep_m, 4, 32, rep_k, 4)`；
4. **`.reshape(BLOCK_M, BLOCK_K // VEC_SIZE)`**：合并前三轴得到 `rep_m * 4 * 32 = BLOCK_M`（行号 $128 b_m + 32 q + r = m$），合并后两轴得到 `rep_k * 4 = BLOCK_K // VEC_SIZE`（列号 $4 b_k + c = k_s$）。

<div class="callout" markdown="1">
**关键编译器原理（为什么不是真的在寄存器里做 Transpose？）**：
Triton 前端语言语义要求 `tl.dot_scaled` 接收逻辑 2D 缩放矩阵 `(BLOCK_M, BLOCK_K // VEC_SIZE)`，以保持跨厂商硬件无关性。但在面向 Blackwell SM100 的后端编译器 Pass 中，Triton 会模式匹配识别“TMA 加载 → `reshape(..., 32, 4, 4)` → `trans(0, 3, 2, 1, 4)` → `reshape(2D)` → `dot_scaled`”这一固定算子图，证明 SMEM 中的物理布局已经与 `tcgen05.mma.scaled` 的硬件 TMEM Scale Layout 完全同构，从而**彻底消除所有寄存器级洗牌指令**，直接生成 `tma.load` → `tcgen05.cp`（SMEM 直达 TMEM）→ `tcgen05.mma.scaled` 的零额外开销指令流！
</div>

### 第五步：为什么 TMA 描述符要将 `(32, 16)` 强行重塑为 `[1, rep_m, rep_k, 2, 256]`？

留意 `initialize_block_scaled` 第 404–410 行的工程技巧：

```python
# Use 5D TMA descriptor [1, rep_m, rep_k, 2, 256] with uint8 elements.
# With 256 elements we better utilize the L2 and don't require the TMA
# engine to emit many small messages (16B) messages as with 32x16xu8.
a_scale_block_shape = [1, rep_m, rep_k, 2, 256]
a_scale = a_scale.reshape(1, a_scale_shape[0], a_scale.shape[1], 2, 256)
```

- TMA 硬件引擎逐行读取最内层连续维度（box inner dimension）。如果直接以 `[rep_m, rep_k, 32, 16]` 的 `uint8` 形状创建 TMA 描述符，最内层仅有 **16 字节**，TMA 必须为每个 512B 瓦片发射 **32 次 16B 微小访存请求**，严重浪费 L2 缓存行（128B / 32B Sector）吞吐并拉高硬件命令队列压力；
- 由于单个瓦片的 512 字节在物理内存中是完全连续的，将其重塑为 **`2 × 256`** 后，最内层宽度跃升至 **256 字节**（同时严格满足 TMA 单维 box 大小限制 $\le 256$ 元素），每个 512B 瓦片仅需 **2 次满载 256B 宽突发事务**，L2 缓存利用率与 TMA 带宽瞬间拉满！最外层补 `1` 是为了构成 5D 张量以匹配 `a_scale_desc.load([0, offs_scale_m, offs_scale_k, 0, 0])` 的 5D 描述符接口。

### 架构演进交互对比：Ampere → Hopper → Blackwell TMEM

通过下方交互组件对比三代 GPU 的异步搬运、张量核原语与累加器驻留位置，直观理解 Blackwell 专用 256 KB TMEM 如何释放寄存器堆压力并承载块缩放数据通路：

<div data-widget="triton-gluon-pipeline"></div>

---

## `tl.dot_scaled` 深度剖析、混合精度与 TMEM 容量预算

### 1. `tl.dot_scaled` 语义与四大精度配置映射

`tl.dot_scaled` 的完整函数签名为：

```python
acc = tl.dot_scaled(lhs, lhs_scale, lhs_format, rhs, rhs_scale, rhs_format, acc)
```

在 Tutorial 10 中，四个 `--format` 选项对应的精确张量形状、类型与硬件配置如下表所示：

| `--format` | `BLOCK_K` | `VEC_SIZE` | `a` 形状与类型 | `scale_a` 形状与类型 | `b.T` 形状与类型 | `scale_b` 形状与类型 | `tl.dot_scaled` 格式对 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`mxfp8`** | `128` | `32` | `(128, 128)` `fp8e4m3` | `(128, 4)` `ue8m0(u8)` | `(128, 256)` `fp8e4m3` | `(256, 4)` `ue8m0(u8)` | `("e4m3", "e4m3")` |
| **`mxfp4`** | `256` | `32` | `(128, 128)` `u8`(2×fp4) | `(128, 8)` `ue8m0(u8)` | `(128, 256)` `u8`(2×fp4) | `(256, 8)` `ue8m0(u8)` | `("e2m1", "e2m1")` |
| **`nvfp4`** | `256` | `16` | `(128, 128)` `u8`(2×fp4) | `(128, 16)` `fp8e4m3` | `(128, 256)` `u8`(2×fp4) | `(256, 16)` `fp8e4m3` | `("e2m1", "e2m1")` |
| **`mixed`** | `128` | `32` | `(128, 128)` `fp8e4m3` | `(128, 4)` `ue8m0(u8)` | `(64, 256)` `u8`(2×fp4) | `(256, 4)` `ue8m0(u8)` | `("e4m3", "e2m1")` |

<div class="callout" markdown="1">
**高频工程陷阱（务必牢记两条非对称规则）**：
1. **`b` 要转置，`scale_b` 绝不转置**：在 `tl.dot_scaled(a, scale_a, ..., b.T, scale_b, ..., accumulator)` 中，`b` 物理存储为 `(N, K // ELEM_PER_BYTE_B)`，传入时须逻辑转置为 `b.T` 以满足 $(M, K) \times (K, N)$ 矩阵乘语义；但 `tl.dot_scaled` 协议强制约定 **`scale_b` 的形状为 `(BLOCK_N, BLOCK_K // VEC_SIZE)`**（沿 $N$ 为行、沿缩减维 $K_s$ 为列），与 `scale_a` 形状 `(BLOCK_M, BLOCK_K // VEC_SIZE)` 对称！若误写为 `scale_b.T`，将立即触发编译错误或静默数值错乱。
2. **FP4 RHS 的列主序（K 连续）硬约束**：由于两个 4-bit FP4 元素必须打包在同一字节中，Blackwell `tcgen05.mma` 要求 FP4 操作数沿归约维 $K$ 连续打包。因此右操作数 $B$ 在显存中按 `(N, K // 2)`（即逻辑 $(K, N)$ 矩阵的**列主序**）存储，再用 TMA 加载 `(BLOCK_N, BLOCK_K // 2)` 后零开销逻辑转置为 `b.T`。在 `mixed` 模式下，虽然硬件允许寄存器中的 FP4 RHS 为行主序，但只要通过 TMA 异步加载，依然**强制要求列主序**。
</div>

### 2. 为什么 Blackwell 必须设置 `disallow_acc_multi_buffer=True`，而 Rubin 可以放开？

请看 `initialize_block_scaled` 中的两段硬件差异配置（第 428–442 行）：

```python
if is_rubin(): # Compute Capability (10, 7)
    num_stages = 6
else:          # Blackwell B200 SM100
    num_stages = 4

configs = {
    ...
    "disallow_acc_multi_buffer": not is_rubin(),
}
```

让我们精确核算 **Blackwell SM100 单 SM 的 256 KB（512 列）TMEM 预算**：

1. **累加器（FP32）占用**：
   $$
   \text{Cols}_{\text{acc}} = \frac{\text{BLOCK\_M} \times \text{BLOCK\_N} \times 4\;\text{B}}{128\;\text{rows} \times 4\;\text{B/col}} = \frac{128 \times 256 \times 4}{512} = 256\;\text{列}\; (128\;\text{KB})
   $$
2. **如果不禁止累加器多缓冲（Double-Buffering Accumulator）**：编译器会为了将当前 Tile 的 Epilogue 与下一个 Tile 的主循环重叠，分配 **2 份累加器缓冲**，总占用 $2 \times 256 = \mathbf{512\;\text{列}}$（恰好吃光全部 256 KB TMEM）！
3. **块缩放因子 TMEM 冲突**：在块缩放矩阵乘中，`scale_a` 与 `scale_b` **同样必须分配在 TMEM 中**（以 `NVFP4` 为例，`rep_m = 1, rep_n = 2, rep_k = 4`，单 Stage 即需 $(1 + 2) \times 4 = 12$ 个 512B 瓦片，每瓦片在 TMEM 占 4 列，多级流水线还需乘以级数）。一旦双缓冲累加器吃光 512 列，TMEM 将直接溢出导致编译失败或回退！因此 Blackwell B200 必须显式传入 `disallow_acc_multi_buffer=True`，保留 256 列 TMEM 供缩放因子流水线缓冲使用。而下一代 Rubin（`(10, 7)`）放宽了片上资源限制，可同时开启累加器多缓冲与 6 级流水线。

### 3. Cluster Launch Control（`--clc`）与流水线深度权衡

当命令行开启 `--clc` 时，封装函数强制执行：

```python
if clc:
    num_stages = min(num_stages, 3)
```

**Cluster Launch Control（CLC）** 是 Blackwell 新增的硬件动态负载均衡机制（详见 **Gluon 12**）：已执行完当前 Tile 的 CTA 可通过硬件指令异步“取消”尚未发射的排队 CTA 并窃取其工作负载，从而无需静态持久循环即可实现动态持久化与尾部效应消除。由于 CLC 状态管理、响应缓冲以及动态调度框架需要额外消耗片上 SMEM 与寄存器/屏障配额，将 `num_stages` 上限钳制在 `3` 可防止 SMEM 溢出（`BLOCK_M=128, BLOCK_N=256, BLOCK_K=256` 下单级数据 + 缩放约占 54–60 KB，3 级恰好安全落在 228 KB SMEM 预算内）。

---

## 跨厂商对比：Blackwell `tcgen05` vs AMD CDNA4 (`gfx950`) Scaled MFMA

Tutorial 10 在同一份脚本中给出了 AMD CDNA4（`gfx950`）的 `mxfp4` 完整实现，为对比两家架构的微缩放硬件哲学提供了绝佳范本：

| 对比维度 | **NVIDIA Blackwell (SM100)** | **AMD CDNA4 (`gfx950`)** |
| :--- | :--- | :--- |
| **执行粒度与数据驻留** | 异步单线程发射 `tcgen05.mma.scaled`；操作数在 SMEM，缩放因子与累加器在 **256 KB 专用 TMEM** | 64-Thread Wavefront 同步执行 `mfma_scaled`；操作数与缩放因子经 **VGPR 寄存器** 喂入 |
| **原生支持格式** | `MXFP8`、`MXFP4`、`NVFP4`、混合精度 | OCP `MXFP4` / `MXFP8`（仅 `UE8M0`，`VEC_SIZE=32`） |
| **最小缩放预重排块** | `128 × 4`（512 B），5D 布局 `[M//128, K//(4V), 32, 4, 4]` | `32 × 8`（256 B，对应 `32×256` 操作数块），按 4 次 MFMA 打包 |
| **预重排核心目标** | 匹配 TMEM 4-Warp × 32-Lane 物理通路与 256B TMA 突发传输 | 消除 Wavefront 内线程沿 $K$ 的跨步访问，使单线程 4 次 MFMA 缩放连续（可向量化加载），且连续线程合并访存（支持绕过 LDS） |
| **缩放反重排映射** | `reshape(rep_m, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4)` | `mfma_nonkdim=32`: `permute(0, 3, 1, 4, 2, 5)`<br>`mfma_nonkdim=16`: `permute(0, 5, 3, 1, 4, 2, 6)` |
| **输出写回优化** | TMA 异步存储 `c_desc.store(...)` | `tl.store(..., cache_modifier=".wt")` 写穿透避免污染 L2 |

仔细对照 CDNA4 两种 `mfma_nonkdim` 在 64 线程 Wavefront 下的 `shuffle_scales_cdna4` 打包逻辑：
- **`mfma_nonkdim = 32`**（指令 `mfma_scaled_32x32x64`）：64 线程按 `2_k × 32_m` 排布（沿 $M$ 分布 32 线程、沿 $K=64$ 分布 2 线程，每线程每次 MFMA 负责 32 个元素即 1 个缩放因子）。单个 `32×256` 操作数块沿 $K$ 切成 4 个连续 `32×64` 子块（`op 0, 1, 2, 3`），对应的 `32×8` 缩放块先重塑为 `(sm//32, 32_m, sn//8, 4_ops, 2_k, 1)`，经 `permute(0, 2, 4, 1, 3, 5)` 变为 `(sm//32, sn//8, 2_k, 32_m, 4_ops, 1)`——不仅 64 个线程连续排布，且每个线程 4 次 MFMA 所需的 4 个缩放字节紧邻存放在最内层！
- **`mfma_nonkdim = 16`**（指令 `mfma_scaled_16x16x128`）：64 线程按 `4_k × 16_m` 排布（沿 $M$ 分布 16 线程、沿 $K=128$ 分布 4 线程）。单个 `32×256` 块沿 $M$ 分为 2 个 `M=16`、沿 $K$ 分为 2 个 `K=128`（共 `op 0, 1, 2, 3`）。缩放块重塑为 7 维 `(sm//32, 2_m_ops, 16_m, sn//8, 2_k_ops, 4_k, 1)` 并经 `permute(0, 3, 5, 2, 4, 1, 6)` 变为 `(sm//32, sn//8, 4_k, 16_m, 2_k_ops, 2_m_ops, 1)`，最内层自然形成 `op 0, op 2, op 1, op 3` 的 4 字节打包顺序，核函数内恰好以逆置换 `permute(0, 5, 3, 1, 4, 2, 6)` 还原并由 ROCm 后端折叠为无开销的向量加载与 VGPR 直送。

---

## 深度推导与工程自测题

{% details 自测题 1：手算 5D Swizzle 与 5D TMA 描述符的精确字节坐标 %}

**题目**：给定矩阵维度 $M = 8192, K = 8192$，采用 **NVFP4** 格式（`VEC_SIZE = 16`）。请计算矩阵 $A$ 中第 $m = 205$ 行、第 $k_{\text{elem}} = 600$ 列的元素所对应的 `E4M3` 缩放因子：
1. 在逻辑 2D 缩放张量中的坐标 $(m, k_s)$；
2. 在 5D 打包张量 `[M // 128, K // 64, 32, 4, 4]` 中的精确五维索引 $(b_m, b_k, r, q, c)$；
3. 在单个 512 字节原子块内的字节偏移，以及在 5D TMA 张量 `[1, M // 128, K // 64, 2, 256]` 中的五维索引；
4. 验证核函数中 `.trans(0, 3, 2, 1, 4).reshape(...)` 能否将其精确还原回 $(m, k_s)$。

**完整解答**：

1. **逻辑 2D 坐标**：
   - `NVFP4` 每 16 个元素共享 1 个缩放因子，故：
     $$
     k_s = \lfloor 600 / 16 \rfloor = 37 \quad (\text{覆盖 } k_{\text{elem}} \in [592, 607])
     $$
   - 逻辑 2D 坐标为 $(m, k_s) = (205,\; 37)$，缩放张量逻辑总尺寸为 $(8192,\; 512)$。

2. **5D 打包坐标 $(b_m, b_k, r, q, c)$**：
   - 沿 $M$ 轴分解 $m = 205$：
     $$
     b_m = \lfloor 205 / 128 \rfloor = 1, \quad m \bmod 128 = 77
     $$
     $$
     q = \lfloor 77 / 32 \rfloor = 2, \quad r = 77 \bmod 32 = 13
     $$
     验算：$128 \times 1 + 32 \times 2 + 13 = 128 + 64 + 13 = 205$。
   - 沿 $K_s$ 轴分解 $k_s = 37$：
     $$
     b_k = \lfloor 37 / 4 \rfloor = 9, \quad c = 37 \bmod 4 = 1
     $$
     验算：$4 \times 9 + 1 = 37$。
   - 故 5D 打包索引为 **$(b_m, b_k, r, q, c) = (1,\; 9,\; 13,\; 2,\; 1)$**。

3. **512B 块内偏移与 5D TMA 索引**：
   - 块内线性字节偏移：
     $$
     \text{offset}_{\text{512B}} = 16 r + 4 q + c = 16 \times 13 + 4 \times 2 + 1 = 208 + 8 + 1 = 217
     $$
   - 将 $[0, 511]$ 重塑为 `[2, 256]`：$\lfloor 217 / 256 \rfloor = 0$，$217 \bmod 256 = 217$。
   - 因此在 5D TMA 张量 `[1, 64, 128, 2, 256]` 中的坐标为 **$(0,\; 1,\; 9,\; 0,\; 217)$**。

4. **逆变换校验**：
   - 核函数加载第 `pid_m = 1` 的块（含 `rep_m = 1`，即 $b_m = 1$），当内层循环到达覆盖 $b_k = 9$ 的 $K$-Tile（对 `BLOCK_K=256, rep_k=4`，第 $k_{\text{iter}} = \lfloor 9 / 4 \rfloor = 2$ 次迭代，局部 $b_k' = 9 \bmod 4 = 1$）时：
   - `.reshape(1, 4, 32, 4, 4)` 还原局部分量 $(0,\; 1,\; 13,\; 2,\; 1)$；
   - `.trans(0, 3, 2, 1, 4)` 重排为 $(0,\; 2,\; 13,\; 1,\; 1)$；
   - `.reshape(128, 16)` 合并得局部行 $0 \times 128 + 2 \times 32 + 13 = 77$（全局 $128 + 77 = 205$），局部列 $1 \times 4 + 1 = 5$（全局 $2 \times 16 + 5 = 37$）。与 $(205, 37)$ 完全一致！

{% enddetails %}

{% details 自测题 2：核算 4 种格式的单 Stage SMEM 占用与 Blackwell SM100 流水线极限 %}

**题目**：在 Tutorial 10 的默认配置下（`BLOCK_M = 128, BLOCK_N = 256`，`NUM_STAGES = 4`），分别计算 **`MXFP8`**、**`MXFP4`**、**`NVFP4`** 与 **`mixed`（MXFP8 × MXFP4）** 单个流水线 Stage 的共享内存（SMEM）占用（含操作数 $A, B$ 与缩放因子 `scale_a, scale_b`），计算 4 级流水线总 SMEM 占用，并判断是否超出 Blackwell B200 单 SM 的 228 KB SMEM 上限。

**完整解答**：

1. **`MXFP8`**（`BLOCK_K = 128, VEC_SIZE = 32, ELEM_A = 1, ELEM_B = 1`）：
   - $A$: $128 \times 128 \times 1\;\text{B} = 16\;\text{KB}$；
   - $B$: $256 \times 128 \times 1\;\text{B} = 32\;\text{KB}$；
   - $\text{scale}_a$: `rep_m=1, rep_k=1` $\Rightarrow 1 \times 1 \times 512\;\text{B} = 0.5\;\text{KB}$；
   - $\text{scale}_b$: `rep_n=2, rep_k=1` $\Rightarrow 2 \times 1 \times 512\;\text{B} = 1.0\;\text{KB}$；
   - 单 Stage 合计：$49.5\;\text{KB}$；**4 级流水线合计：$198.0\;\text{KB} \le 228\;\text{KB}$**（安全，余量 $30\;\text{KB}$ 用于 `mbarrier` 与 Epilogue 暂存）。

2. **`MXFP4`**（`BLOCK_K = 256, VEC_SIZE = 32, ELEM_A = 2, ELEM_B = 2`）：
   - $A$: $128 \times (256/2) \times 1\;\text{B} = 16\;\text{KB}$；
   - $B$: $256 \times (256/2) \times 1\;\text{B} = 32\;\text{KB}$；
   - $\text{scale}_a$: `rep_m=1, rep_k=2` $\Rightarrow 1 \times 2 \times 512\;\text{B} = 1.0\;\text{KB}$；
   - $\text{scale}_b$: `rep_n=2, rep_k=2` $\Rightarrow 2 \times 2 \times 512\;\text{B} = 2.0\;\text{KB}$；
   - 单 Stage 合计：$51.0\;\text{KB}$；**4 级流水线合计：$204.0\;\text{KB} \le 228\;\text{KB}$**（安全）。

3. **`NVFP4`**（`BLOCK_K = 256, VEC_SIZE = 16, ELEM_A = 2, ELEM_B = 2`）：
   - $A$: $16\;\text{KB}$；$B$: $32\;\text{KB}$；
   - $\text{scale}_a$: `rep_m=1, rep_k=4` $\Rightarrow 1 \times 4 \times 512\;\text{B} = 2.0\;\text{KB}$；
   - $\text{scale}_b$: `rep_n=2, rep_k=4` $\Rightarrow 2 \times 4 \times 512\;\text{B} = 4.0\;\text{KB}$；
   - 单 Stage 合计：$54.0\;\text{KB}$；**4 级流水线合计：$216.0\;\text{KB} \le 228\;\text{KB}$**（紧贴 228 KB 上限，仅余 $12\;\text{KB}$！这也是开启 `--clc` 后必须将 `num_stages` 降至 `3`——释放 $54\;\text{KB}$ SMEM——的根本原因！）。

4. **`mixed`（MXFP8 × MXFP4）**（`BLOCK_K = 128, VEC_SIZE = 32, ELEM_A = 1, ELEM_B = 2`）：
   - $A$: $128 \times 128 \times 1\;\text{B} = 16\;\text{KB}$；
   - $B$: $256 \times (128/2) \times 1\;\text{B} = 16\;\text{KB}$；
   - $\text{scale}_a$: $0.5\;\text{KB}$；$\text{scale}_b$: $1.0\;\text{KB}$；
   - 单 Stage 合计：$33.5\;\text{KB}$；**4 级流水线合计：$134.0\;\text{KB} \le 228\;\text{KB}$**（SMEM 极其充裕，工程调优中可尝试增大 `num_stages` 或在 SMEM 允许范围内调优 Tile）。

{% enddetails %}

{% details 自测题 3：生产环境 NVFP4 两级缩放（含 FP32 Global Scale）量化推导与核函数改造 %}

**题目**：在实际 LLM 推理中，激活矩阵 $A$ 的全局绝对最大值为 $\max(|A|) = 120.0$，权重矩阵 $B$ 的全局绝对最大值为 $\max(|B|) = 3.6$。若直接套用 NVFP4 的 `E4M3` 块缩放而不使用 Per-Tensor FP32 全局缩放，可能面临什么数值风险？请写出标准的 NVFP4 两级量化公式，并说明如何以最小代价修改 `block_scaled_matmul_kernel` 的 Epilogue 以支持全局缩放融合。

**完整解答**：

1. **不使用 Per-Tensor 全局缩放的风险**：
   - `E4M3` 块缩放的最大有限值为 $448.0$，最小正规正数为 $2^{-6} = 0.015625$（最小次正规正数为 $2^{-9} \approx 0.00195$）。
   - 对于权重 $B$（$\max(|B|) = 3.6$），某权重子块的最大值可能小至 $0.02$，除以 `E2M1` 满量程 $6.0$ 得理想块缩放 $0.00333$，直接落入 `E4M3` 次正规区（精度退化到 1–2 bit 甚至下溢归零）；反之若激活中出现极端离群值 $> 2688.0$，则会直接超出 `448 × 6` 上限发生饱和截断。

2. **NVFP4 两级量化标准推导**：
   - 选定 FP32 标量全局编码缩放因子（将张量满量程对齐到 $448.0 \times 6.0 = 2688.0$）：
     $$
     S_{\text{enc}, A} = \frac{448.0 \times 6.0}{\max(|A|)} = \frac{2688.0}{120.0} = 22.4, \qquad
     S_{\text{enc}, B} = \frac{2688.0}{3.6} \approx 746.67
     $$
     对应的反量化（解码）全局缩放因子为倒数 $S_{\text{dec}, A} = S_{\text{enc}, A}^{-1} = \frac{120.0}{2688.0}$，$S_{\text{dec}, B} = S_{\text{enc}, B}^{-1} = \frac{3.6}{2688.0}$。
   - 对每个 16 元素微块 $g$，计算放大后的 `E4M3` 块缩放因子：
     $$
     s^{(A)}_{m, g} = \text{round}_{\text{E4M3}}\!\left(\frac{\max(|A_{m, g}|) \cdot S_{\text{enc}, A}}{6.0}\right) \in (0,\; 448.0]
     $$
     此时 $B$ 中原最大值为 $0.02$ 的微块缩放变为 $\frac{0.02 \times 746.67}{6.0} \approx 2.49$，完美落在 `E4M3` 全 3-bit 尾数的高精度正规区间！
   - 对块内每个元素量化至 `E2M1`：
     $$
     \hat{A}_{m, k} = \text{round}_{\text{E2M1}}\!\left(\frac{A_{m, k} \cdot S_{\text{enc}, A}}{s^{(A)}_{m, g}}\right)
     $$
   - 矩阵乘法恢复精确量纲：
     $$
     A \cdot B \approx \underbrace{\left(S_{\text{dec}, A} \cdot S_{\text{dec}, B}\right)}_{\alpha_{\text{global}} \in \text{FP32}} \cdot \underbrace{\left(\hat{A} \odot s^{(A)}\right) @ \left(\hat{B} \odot s^{(B)}\right)}_{\text{硬件 } \texttt{tl.dot\_scaled} \text{ 输出 } \texttt{accumulator}}
     $$

3. **零额外内存开销的核函数 Epilogue 改造**：
   - 在核函数参数列表增加一个标量（或 0D 指针）`alpha_ptr`（在 Host 端预计算好 $\alpha_{\text{global}} = S_{\text{dec}, A} \cdot S_{\text{dec}, B}$，或直接在 GPU 端加载两个标量相乘）；
   - 主循环内层 `tl.dot_scaled` **一行不动**；
   - 仅在循环结束后的 Epilogue（第 243 行）融合一次寄存器级乘加：
     ```python
     alpha = tl.load(alpha_ptr)  # 标量 broadcast，单次 L1/Constant Cache 读取
     c_desc.store([offs_am, offs_bn], (accumulator * alpha).to(output_dtype))
     ```
   - 由于每个 Output Tile（$128 \times 256 = 32768$ 元素）仅执行一次标量乘法，额外计算开销趋近于零，同时将 NVFP4 的端到端模型精度拉近至 BF16 水准。

{% enddetails %}
