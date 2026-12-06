本精学指南深入剖析 Gluon 第 07 讲**持久化内核（Persistent Kernels）**与**跨分块软件流水线（Cross-Tile Software Pipelining）**的底层硬件机制。我们将从**波次量化（Wave Quantization）**的数学建模出发，结合 L2 缓存分组调度交互演示、环形缓冲区（Ring Buffer）相位翻转追踪、`STEALB` 共享内存双模借用安全证明、跨分块异步流水线时空甘特图，以及 Blackwell **Tensor Memory（TMEM）双缓冲**容量与并发推导，完整打通从传统一格一程序模型到工业级持久化 GEMM 的每一道工程关卡。

---

## 1. 系统定位与瓶颈诊断：为何传统 Grid 调度在 Hopper/Blackwell 上遇阻

在现代 GPU（Hopper SM90 / Blackwell SM100）的高性能矩阵乘法内核中，单个 CTA（Program Instance）几乎必然独占一个 SM 的全部片上资源：

- **共享内存（SMEM）**：3–4 级异步操作数流水线缓冲区加上收尾缓冲区通常占用 $208\text{–}224\text{ KB}$（接近每 SM $228\text{ KB}$ 上限）；
- **寄存器堆 / TMEM**：Hopper 8-Warp WGMMA 累加器 `[128, 256]` FP32 独占 $128\text{ KB}$ 寄存器（占用 SM 256 KB 寄存器堆的一半），Blackwell `tcgen05` 单缓冲占用 $128\text{ KB}$ TMEM（双缓冲独占全部 $256\text{ KB}$ TMEM）。

由此导致的最直接硬件后果是：**SM 占用率（Occupancy）严格等于 1**——同一时刻每个 SM 上只能驻留 1 个 CTA。在传统非持久化模型（`grid = (cdiv(M, BM), cdiv(N, BN))`）下，这会引发三重系统瓶颈：

1. **硬性 CTA 退出屏障（Zero Cross-Tile Overlap）**：由于 SM 槽位唯一，硬件块调度器（GigaThread Engine）必须等待 Tile $t$ 完成最后一次 MMA 排空、将累加器从寄存器/TMEM 拷贝到 SMEM、执行 `tma.async_store` 并**彻底等待 `tma.store_wait(0)` 返回且 CTA 销毁退出**后，才能在同一 SM 上启动 Tile $t+1$ 并冷启动 TMA 预取序言（Prologue）。整个 Epilogue + CTA 重启 + Prologue 期间，Tensor Core 完全空转。
2. **波次量化（Wave Quantization）与调度开销**：当总分块数 $N_{\text{tiles}}$ 不是物理 SM 数 $N_{\text{SM}}$ 的整数倍时，最后一个波次（Tail Wave）仅有部分 SM 工作；而静态 CTA 销毁/重建与 `mbarrier` 重复初始化在中小 $K$ 维度下放大了固定开销。
3. **硬件调度器对 L2 数据复用盲视**：硬件动态调度按固定光栅/硬件哈希顺序发射 CTA，缺乏面向 GEMM $A/B$ 矩阵条带复用的显式调度控制。

**持久化内核（Persistent Kernel）**将启动网格缩减为 `grid = (min(num_sms, num_pid), )`，让每个 SM 上的唯一常驻 CTA 通过外层循环连续接管多个输出分块。这一架构转变解锁了两项核心能力：

- **完全自主的 Tile 调度策略**（如 `GroupedPersistentTileScheduler` 显式优化 L2 命中率）；
- **跨分块软件流水线（Inter-Tile Software Pipelining）**：将 Tile $t$ 的 Epilogue（TMA Store）与 Tile $t+1$ 的 Prologue（TMA Load 预取）乃至首拍 MMA 深度重叠，彻底消除 CTA 退出屏障。

---

## 2. 波次量化与跨分块流水线收益的数学建模

### 2.1 波次量化（Wave Quantization）与 SM 有效利用率

设矩阵尺寸为 $(M, N, K)$，输出分块形状为 $(B_M, B_N)$，GPU 物理 SM 数为 $N_{\text{SM}}$，在占用率为 1 的前提下，总输出分块数与执行波次数为：

$$N_{\text{tiles}} = \left\lceil \frac{M}{B_M} \right\rceil \cdot \left\lceil \frac{N}{B_N} \right\rceil, \qquad W = \left\lceil \frac{N_{\text{tiles}}}{N_{\text{SM}}} \right\rceil$$

假设各输出分块耗时相近，理想静态负载下的 **SM 波次利用率（Wave Efficiency）**为：

$$\eta_{\text{wave}} = \frac{N_{\text{tiles}}}{N_{\text{SM}} \cdot W} = \frac{N_{\text{tiles}}}{N_{\text{SM}} \cdot \lceil N_{\text{tiles}} / N_{\text{SM}} \rceil}$$

以本教程基准测试规模 $M = N = 8192$、$(B_M, B_N) = (128, 256)$ 为例：

$$N_{\text{tiles}} = \frac{8192}{128} \times \frac{8192}{256} = 64 \times 32 = 2048$$

| 典型配置 | $N_{\text{tiles}} / N_{\text{SM}}$ | 波次数 $W$ | 最大单 SM 分块数 | 最小单 SM 分块数 | 理论波次利用率 $\eta_{\text{wave}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 132 SM（如 H100 SXM5） | 15.52 | 16 | 16 | 15 | $2048 / (132 \times 16) = 96.97\%$ |
| 148 SM（如 B200） | 13.84 | 14 | 14 | 13 | $2048 / (148 \times 14) = 98.84\%$ |
| 极端小规模（如 $N_{\text{tiles}} = N_{\text{SM}} + 1$） | $\approx 1.01$ | 2 | 2 | 1 | $\approx 50.3\%$ |

> **为什么静态持久化在 13.5–15.5 块/SM 区间仍可能遭遇尾延迟？**
> 在非持久化内核中，若某个 SM 因 DRAM/L2 争用导致前 15 个分块略慢，硬件调度器会自动把第 16 波的尾部分块交给先空闲的 SM；而在静态持久化调度器中，每个 SM 的任务列表在编译/初始化期即已锁死，运行时 TMA 延迟抖动（Runtime Drift）会累积到整个外层循环末尾，形成长尾等待。

### 2.2 跨分块流水线对每分块耗时的压缩模型

设单个输出分块沿 $K$ 维包含 $N_K = \lceil K / B_K \rceil$ 次迭代。对于非持久化内核，单分块完整执行周期由五个串行/半串行阶段构成：

$$T_{\text{non-persist}}(K) = T_{\text{CTA-launch}} + T_{\text{prologue}} + (N_K - S + 2)\, T_{\text{steady}} + T_{\text{drain}} + T_{\text{epilogue}}$$

其中 $S = \texttt{num\_buffers}$，$T_{\text{epilogue}} = T_{\text{acc}\to\text{smem}} + T_{\text{tma-store}}$。记非计算固定开销之和为 $T_{\text{overhead}} = T_{\text{CTA-launch}} + T_{\text{prologue}} + T_{\text{epilogue}}$，则有效计算时间占比为：

$$\rho_{\text{non-persist}}(K) = \frac{T_{\text{mma}}(K)}{T_{\text{mma}}(K) + T_{\text{overhead}}}$$

当切换为**跨分块流水线持久化内核（`persistent_matmul_pipelined_kernel`）**后：

1. $T_{\text{CTA-launch}}$ 在整个内核生命周期内仅支付 1 次，均摊至每个分块为 $T_{\text{CTA-launch}} / W \to 0$；
2. Tile $t+1$ 的前 $S - 1$ 次 TMA 加载序言直接融合进 Tile $t$ 的最后 $S - 2$ 次 MMA 排空循环；
3. Tile $t$ 的异步 TMA Store 与 Tile $t+1$ 的首拍 MMA 并发重叠。

因此，除首尾边界分块外，稳态单分块耗时收敛为：

$$T_{\text{persist-pipelined}}(K) \approx \max\!\Big(T_{\text{mma}}(K),\; T_{\text{load}}(K)\Big) + T_{\text{acc}\to\text{smem, exposed}}$$

当 $K$ 较小时（例如 $K = 512, B_K = 64 \implies N_K = 8$），$T_{\text{overhead}}$ 原本占总耗时的 $35\%\text{–}45\%$，消除 CTA 屏障并隐藏 Prologue/TMA Store 后立刻带来爆发性加速：Blackwell 吞吐量从 `615.86` 跃升至 `993.50 TFLOPS/s`（**+61.3%**），Hopper 从 `491.74` 提升至 `539.88 TFLOPS/s`（**+9.8%**）。

---

## 3. L2 缓存局部性与持久化调度器深度对比

在 `07-persistence.py` 中，一个极具启发性的实测现象是：直接套用 `PersistentTileScheduler` 后，Blackwell 吞吐量不升反降（`1175.70 -> 1142.26 TFLOPS/s`），且 `ncu` 显示 L2 命中率暴跌近 10 个百分点（`61.11% -> 52.93%`）。

### 3.1 交互演示：L2 Swizzle 分组调度原理

调节下方交互式组件中的矩阵网格与 `GROUP_SIZE_M` 参数，观察普通线性遍历与分组重排（Super-Grouping）下并行活跃分块对 $A/B$ 矩阵条带的 L2 复用差异：

<div data-widget="triton-l2-swizzle"></div>

### 3.2 `PersistentTileScheduler` vs `GroupedPersistentTileScheduler` 访存拓扑分析

对于 $64 \times 32 = 2048$ 个输出分块（$N_{\text{pid\_m}} = 64, N_{\text{pid\_n}} = 32$）与 $N_{\text{SM}} = 148$ 个 SM：

1. **`PersistentTileScheduler`（静态连续分段 + 沿 $M$ 反线性化）**：
   - 每个 SM $s \in [0, 147]$ 被分配连续的 $14$ 个线性 ID：$[14s, 14s + 13]$。
   - 在 $t=0$ 时刻，全部 148 个 SM 并发访问的 `tile_id` 为 $\{0, 14, 28, 42, \dots, 2058\}$，**均匀散布在整个 $64 \times 32$ 输出矩阵的几乎全部 64 行和 32 列上**！
   - 导致同一时刻全体 SM 的工作集覆盖了完整的 $A$（$8192 \times K$）和完整的 $B$（$K \times 8192$），远超 L2 缓存容量，L2 命中率跌至 **52.93%**。

2. **`GroupedPersistentTileScheduler(GROUP_SIZE_M = 8)`（轮询步进 + 宽度 $G=8$ 超分组）**：
   - 步进映射：`tile_id = start_pid + idx * num_programs`。在第 0 轮（`idx = 0`），全部 148 个 SM 并发处理 `tile_id` $\in [0, 147]$，而非分散到 $[0, 2047]$。
   - 超分组映射：每个组包含 $G \times N_{\text{pid\_n}} = 8 \times 32 = 256$ 个分块。于是第 0 轮的 148 个并发 SM **全部落在第 0 个行组（$pid_m \in [0, 7]$）的前 $\lceil 148 / 8 \rceil = 19$ 列（$pid_n \in [0, 18]$）内**！
   - 此时并行 SM 的并发工作集：
     - $A$ 矩阵仅需读取 $8$ 个行分块（占总 $A$ 体积的 $8 / 64 = 12.5\%$），每条 $A$ 行分块被同组约 $18.5$ 个 SM 共享复用；
     - $B$ 矩阵仅需读取 $19$ 个列分块，每条 $B$ 列分块被垂直方向 $G = 8$ 个 SM 共享复用。
   - 因此 Blackwell L2 命中率一举飙升至 **70%**，吞吐量恢复并反超基线（`1179.94 TFLOPS/s`）。

<div class="callout" markdown="1">
<strong>为什么 Hopper 上 <code>GroupedPersistentTileScheduler</code> 反而变慢？</strong><br>
实验测得 Hopper（H100，50 MB L2，相对较小的 132 SM 并发带宽压力）在基础持久化内核下 L2 命中率已达 <strong>86%</strong>（非持久化为 89%），已接近缓存饱和点。引入轮询步进后，最后 1 轮（尾波）任务与各 SM 间的动态漂移耦合反而加剧了负载不均衡，因此在 Hopper 上直接使用 <code>PersistentTileScheduler</code> 更优。这正是架构感知调优（Architecture-Aware Tuning）的典型案例。
</div>

---

## 4. 环形缓冲区索引、相位翻转与 `STEALB` 双模借用严格证明

### 4.1 环形缓冲区指针与 `mbarrier` 相位翻转（Phase Rollover）

在异步 TMA + `mbarrier` 流水线中，每个缓冲槽位 `stage` $\in \{0, 1, \dots, S-1\}$ 绑定一个独立的硬件 `mbarrier`（`bars[stage]`），硬件通过 1-bit **相位（Phase）**区分“当前轮次完成”与“上一轮次残留完成”。

经典的显式增量写法维护 `(stage, phase)` 二元组：

```python
# 经典环形状态机写法
stage = (stage + 1) % num_stages
phase ^= (stage == 0)   # 每绕环一周（stage 回绕到 0），翻转 1-bit phase
```

Gluon 第 07 讲采用了更简洁、无条件分支的**单调递增计数器写法**（`producer` 与 `consumer`）：

```python
# Gluon 07-persistence.py 单调计数器写法
index = consumer % num_buffers
phase = (consumer // num_buffers) & 1
consumer += 1
```

二者在数学上**完全同构**：对于任意第 $t \ge 0$ 次操作，设 $t = q \cdot S + r$（其中 $q = \lfloor t / S \rfloor$ 为完整绕环圈数，$r = t \bmod S$ 为槽位编号），则：
- 当 $r$ 从 $S-1$ 递增回绕至 $0$ 时，$q$ 恰好加 $1$，从而 $q \bmod 2 = (t \mathbin{/\!/} S) \mathbin{\&} 1$ 恰好执行一次异或翻转 `phase ^= 1`；
- 关键工程优势在于：**跨输出分块（Tile $t \to$ Tile $t+1$）时无需重置 `producer`、`consumer` 或重新调用 `mbarrier.init`**！只要 `producer` 与 `consumer` 在整个持久化外层循环中持续单调递增，上一分块末尾留下的 `mbarrier` 硬件相位与下一分块开头的期待相位天然无缝衔接。

### 4.2 SMEM 容量预算与 `STEALB` 借用动机

对于核心最优分块配置 `(BLOCK_M, BLOCK_N, BLOCK_K) = (128, 256, 64)`、FP16（2 字节/元素），各片上共享内存对象的精确字节数如下：

| 共享内存对象 | 形状（FP16） | 单块大小 | 4 级流水线 + 独立 `c_smem` | 3 级流水线 + 独立 `c_smem` | **4 级流水线 + `STEALB=True`** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `a_bufs` | `[S, 128, 64]` | 16 KB | $4 \times 16 = 64\text{ KB}$ | $3 \times 16 = 48\text{ KB}$ | $4 \times 16 = 64\text{ KB}$ |
| `b_bufs` | `[S + STEALB, 64, 256]` | 32 KB | $4 \times 32 = 128\text{ KB}$ | $3 \times 32 = 96\text{ KB}$ | $5 \times 32 = 160\text{ KB}$ |
| `c_smem` | `[128, 256]` | 64 KB | $64\text{ KB}$ | $64\text{ KB}$ | **0 KB（借用 2 块 `b_bufs`）** |
| **合计（不含 bars）** | — | — | **256 KB（超限！）** | **208 KB（OK）** | **224 KB（$\le 228\text{ KB}$ OK！）** |

在普通持久化内核（`persistent_matmul_kernel`）中，`a_bufs`/`b_bufs` 的活跃周期在 `tma.store_wait(0)` 之前结束，与 `c_smem` 互不重叠，因此编译器可将其映射到重叠的 SMEM 物理地址（峰值仅 $\max(192, 64) = 192\text{ KB}$）。但在**跨分块流水线内核**中，Tile $t$ 的写回缓冲区必须在 Tile $t+1$ 的预取 `a_bufs`/`b_bufs` 活跃期间继续持有数据，导致生命周期重叠：独立分配 `c_smem` 需要 $256\text{ KB}$，超出硬件 $228\text{ KB}$ 上限！

`STEALB` 通过仅增加 **1 个** $B$ 缓冲槽（$+32\text{ KB}$，总计 $224\text{ KB} \le 228\text{ KB}$），利用“主循环在收尾瞬间只占用了 3 个预取槽位”的空窗期，将空闲的 **2 个** $B$ 槽位（共 $2 \times 32 = 64\text{ KB}$）临时重新解释为输出缓冲 `c0_buf` 与 `c1_buf`！

### 4.3 `STEALB` 双模索引无冲突安全证明（$S = 4, \texttt{STEALB} = 1$）

追踪单次外层循环末尾（Tile $t$ 排空 + Tile $t+1$ 序言融合后）的精确指针状态：

- 设 Tile $t$ 的 $K$ 维总迭代次数为 $N_K$，则进入收尾阶段执行 `c0_buf`/`c1_buf` 写入前：
  - `consumer` 已消费完 Tile $t$ 的全部 $N_K$ 次迭代，故进入 Tile $t+1$ 首拍 MMA 时将从 `consumer` $= C_0$ 开始；
  - Tile $t+1$ 的序言共预发射了 $S - 1 = 3$ 次 TMA 加载（`ki = 0, 64` 共 2 次 + `k = 128` 共 1 次），因此此刻 `producer` $= P_0 = C_0 + 3$。
- **此刻正在被 Tile $t+1$ 预取占用的 `b_bufs` 槽位**（共 3 个）为：
  $$\big\{\,(P_0 - 3) \bmod 5,\;\; (P_0 - 2) \bmod 5,\;\; (P_0 - 1) \bmod 5\,\big\}$$
- **此刻 Epilogue 借用来存放 `c0, c1` 并发射异步 TMA Store 的 `b_bufs` 槽位**（共 2 个）为：
  $$\big\{\,P_0 \bmod 5,\;\; (P_0 + 1) \bmod 5\,\big\}$$

由于连续 5 个整数 $\{P_0 - 3, P_0 - 2, P_0 - 1, P_0, P_0 + 1\}$ 对模 $5$ 构成**完系（Complete Residue System）**，5 个槽位两两严格互异，**零覆盖冲突！**

具体数值轨迹表（假设 $N_K = 8$，即 $K = 512, B_K = 64, S = 4, S + \texttt{STEALB} = 5$）：

| 执行阶段 | 操作 | `producer` | `consumer` | `a_idx = t%4` | `b_idx = t%5` | `phase = (t//4)&1` | `b_bufs[0..4]` 状态说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Tile 0 序言 | Load $k=0,64,128$ | $0 \to 3$ | $0$ | $0,1,2$ | $0,1,2$ | — | `[T0.k0, T0.k1, T0.k2, -, -]` |
| Tile 0 首拍 | MMA $k=0$ | $3$ | $0 \to 1$ | $0$ | $0$ | `0` | 消费 `b[0]` |
| Tile 0 稳态 | Load $k=3..7$ / MMA $k=1..5$ | $3 \to 8$ | $1 \to 6$ | 轮转 mod 4 | 轮转 mod 5 | `0` $\to$ `1` | 最多 3 槽在途加载 + 1 槽 MMA 消费 |
| Tile 0 排空 + Tile 1 序言 | Load T1 $k=0,1$ / MMA T0 $k=6,7$ | $8 \to 10$ | $6 \to 8$ | L:`0,1` / M:`2,3` | L:`3,4` / M:`1,2` | M:`1,1` | T0 全部 MMA 发射完；T1 加载写入 `b[3], b[4]` |
| Tile 1 序言末拍 | Load T1 $k=2$ | $10 \to 11$ | $8$ | `2` | `0` | — | T1 占 **`b[3], b[4], b[0]`**；**`b[1], b[2]` 空闲！** |
| Tile 0 Epilogue | Wait MMA + SplitN + TMA Store | $11$ | $8$ | — | 借 **`11%5=1`**, **`12%5=2`** | — | `c0 -> b[1]`, `c1 -> b[2]`，异步 TMA Store 发射！ |
| Tile 1 首拍 | MMA T1 $k=0$ | $11$ | $8 \to 9$ | `0` | `3` | `(8//4)&1 = 0` | **MMA 读 `b[3]` 与 TMA Store 读 `b[1], b[2]` 完全并发！** |
| Tile 1 同步点 | `tma.store_wait(0, deps=[b_bufs])` | $11$ | $9$ | — | — | — | 确保 `b[1], b[2]` 写回完成，下一行 Load T1 $k=3$ 才安全覆写 `b[1]`！ |

<div class="callout" markdown="1">
<strong>为何 <code>splitn=True</code> 需要 <code>32x32b_splitn</code> 寄存器布局与 <code>.reinterpret()</code>？</strong><br>
当 <code>BLOCK_M = 128, BLOCK_K = 64, BLOCK_N = 256</code> 时，单个 <code>b_buf</code> 的物理形状是 <code>[64, 256]</code>（32 KB），而输出半块 <code>c0, c1</code> 的逻辑形状是 <code>[128, 128]</code>（同样 32 KB）。直接对 <code>[128, 256]</code> FP32 累加器按 $N$ 维切半时，Blackwell TMEM 的默认加载指令可能让单个线程混合持有左右两半的列元素，导致 <code>.split()</code> 触发跨线程 Shuffle 或额外寄存器重排；采用 <code>instr_variant="32x32b_splitn"</code> 硬件加载变体后，左右两半 <code>c0, c1</code> 在寄存器中天然解耦，再通过 <code>b_bufs.index(...).reinterpret(shape=[128, 128], layout=c_half_desc.layout)</code> 零拷贝重解释同一块 32 KB SMEM 物理地址为 <code>c_half_desc</code> 所需的 Swizzle 布局，从而连续发射两次 128×128 TMA Store。
</div>

---

## 5. 跨分块软件流水线时空甘特图（ASCII Pipeline Diagram）

下图精确对比了（A）非持久化内核与（B）`persistent_matmul_pipelined_kernel`（`num_buffers=4, STEALB=True`）在 **TMA Load 引擎**、**Tensor Core（WGMMA / tcgen05）** 与 **TMA Store 引擎**三条硬件流水线上的并发时序：

```text
=====================================================================================================
(A) 非持久化流水线内核 (matmul_pipelined_kernel, Occupancy = 1)
=====================================================================================================
时间轴 ──►
           |<--------------- Tile t (CTA #t) --------------->|  CTA退出  |<----- Tile t+1 (CTA #t+1)
TMA Load : [L t.0][L t.1][L t.2]...[L t.K-1]                 |  & 重建   |[L t+1.0][L t+1.1]...
MMA Core :        [M t.0][M t.1]...[M t.K-2][M t.K-1]        |  气泡!    |         [M t+1.0]...
Epilogue :                                           [C->SMEM][TMA Store]|
                                                     ^^^^^^^^^^^^^^^^^^^^^
                                         Tensor Core 完全停顿（等待 drain + store_wait + CTA重启 + 序言）

=====================================================================================================
(B) 跨分块流水线持久化内核 (persistent_matmul_pipelined_kernel, num_buffers=4, STEALB=True)
=====================================================================================================
时间轴 ──►
           |<-- Tile t 稳态 -->|<-- 融合排空+下块序言 -->|<-- 收尾 -->|<-- Tile t+1 稳态 --->
TMA Load : [L t.K-2][L t.K-1]  [L t+1.0][L t+1.1][L t+1.2]   (已预取完) [wait store][L t+1.3][L t+1.4]
                                  ||       ||                                ^          ||
MMA Core : [M t.K-4][M t.K-3]  [M t.K-2][M t.K-1]  (wait 0)  (取结果)  [M t+1.0]    [M t+1.1][M t+1.2]
                                                                |          ||
TMA Store:                                                   [C->b1,b2][== TMA Store(b1,b2) ==]
                                                                           ^^^^^^^^^^^^^^^^^^^^
                                                   Tile t 的异步 TMA Store 与 Tile t+1 首拍 MMA 完全并行！
                                                   Tile t+1 的 3 次预取 Load 与 Tile t 末尾 MMA 完全并行！
```

仔细观察图（B）中剩下的唯一短气泡——`wait 0 -> take_result -> C->b1,b2` 这一段**单缓冲累加器排空窗口**：由于全内核仅有一个累加器对象 `acc_tmem`（或 Hopper 寄存器累加器），Tile $t+1$ 的首拍 MMA（`M t+1.0`）**必须等到 Tile $t$ 将全部 FP32 累加结果从 TMEM 读出到寄存器之后才能覆盖写入 `acc_tmem`**。这正是下一节 Blackwell TMEM 双缓冲要彻底攻克的最后一道屏障！

---

## 6. Blackwell TMEM 双缓冲（Double-Buffering）深度解析

官方教程在结尾明确指出了 `07-persistence.py` 在 Blackwell 上显著落后于 cuBLAS（例如 $K=4096$ 时 `1143.47` vs `1563.98 TFLOPS/s`）的三大关键原因之一：

> *"Our Blackwell implementation is limited by the shared API we designed for Hopper and Blackwell: we are not double-buffering the accumulator and leaving 256 columns of TMEM unused."*

### 6.1 Blackwell TMEM 硬件拓扑与容量核算

NVIDIA Blackwell（SM100）在每个 SM 内独立配备了一块专用片上存储 **Tensor Memory（TMEM）**，与通用寄存器堆（RF）及共享内存（SMEM）完全物理分离：

- **物理阵列维度**：$128\text{ 行（Lanes）} \times 512\text{ 列（Columns）} \times 32\text{-bit（4 B）} = 262{,}144\text{ B} = \mathbf{256\text{ KB}}$；
- **地址分配粒度**：按列（Column）分配，每列覆盖 128 行 × 4 字节 = 512 字节。

不同累加器分块配置在 TMEM 中的精确占用如下：

| 累加器配置（FP32） | 占用 TMEM 列数 | 占用 TMEM 容量 | 与 256 KB 上限比较 | 硬件并发效果 |
| :--- | ---: | ---: | :--- | :--- |
| 单缓冲 `1 × [128, 128]` | 128 列 | 64 KB | $64 \le 256\text{ KB}$（75% 闲置） | 跨分块需排空等待累加器读出 |
| **双缓冲 `2 × [128, 128]`** | **256 列** | **128 KB** | **$128 \le 256\text{ KB}$（50% 余量）** | **无缝背靠背 Tile 切换，零累加器排空停顿！** |
| 单缓冲 `1 × [128, 256]`（本讲现状） | 256 列 | 128 KB | $128 \le 256\text{ KB}$（**256 列闲置**） | 跨分块需等待 `wait_num_outstanding(0)` + `acc_tmem.load()` |
| **双缓冲 `2 × [128, 256]`** | **512 列** | **256 KB** | **$256 = 256\text{ KB}$（100% 满载）** | **无缝背靠背 Tile 切换 + 最大单指令形状！** |

### 6.2 为什么 Hopper 不能做累加器双缓冲，而 Blackwell TMEM 可以？

- **Hopper（SM90）**：没有 TMEM，WGMMA 的 `[128, 256]` FP32 累加器必须驻留在普通寄存器堆中，单份即占 $128 \times 256 \times 4\text{ B} = 128\text{ KB}$（8 个 Warp = 256 线程，每线程 128 个 32-bit 寄存器）。若做双缓冲，仅累加器就需 $256\text{ KB}$，直接吃光整个 SM 的全部 65,536 个 32-bit 寄存器，连循环计数器、地址寄存器与谓词都无处安放（必定触发 Local Memory Register Spill）。
- **Blackwell（SM100）**：`tcgen05_mma` 由单线程异步发射并直接读写 TMEM，**不消耗通用寄存器**。因此即使采用 `2 × [128, 128]` FP32（$128\text{ KB} \le 256\text{ KB}$）或 `2 × [128, 256]` FP32（$256\text{ KB} \le 256\text{ KB}$），通用寄存器压力几乎不变，同时带来质的流水线跃升：

```text
Blackwell TMEM 双缓冲 + Warp 专业化无气泡时序：
Tensor Core (MMA Warp)  : [==== Tile t -> TMEM[0] ====][==== Tile t+1 -> TMEM[1] ====][==== Tile t+2 -> TMEM[0] ====]
                                                       ^ 无需等待 TMEM[0] 读出！立即切换槽位 1 继续满速计算！
Epilogue Warps (LD/ST)  :                              [Load TMEM[0] -> Cvt -> TMA Store]
                                                                                      [Load TMEM[1] -> Cvt -> TMA Store]
```

当结合 **Warp 专业化（Warp Specialization）**（后续教程主题）时，MMA 专用 Warp 在发射完 Tile $t$ 的最后一条 `tcgen05_mma(..., acc_tmem[0])` 后，仅通过 `tcgen05_commit(epilogue_ready_bar[0])` 通知 Epilogue Warps，随后**零等待**地检查 `epilogue_done_bar[1]`（Tile $t-1$ 早已在上一轮写回完毕），立即向 `acc_tmem[1]` 发射 Tile $t+1$ 的首拍 MMA！Tensor Core 利用率从而跨分块无缝拉满。

---

## 7. 深度推导与工程自测题

{% details 深度推导 1：波次量化下限与小 K 加速比定量拆解 %}
**题目**：
在 Blackwell GPU（设 $N_{\text{SM}} = 148$）上运行 $M = N = 8192$、$(B_M, B_N, B_K) = (128, 256, 64)$ 的 FP16 GEMM。
1. 当 $K = 512$ 时，实测 `nonpersistent = 615.86 TFLOPS/s`，`pipelined = 993.50 TFLOPS/s`。请根据总浮点运算量 $2MNK$ 反算两者的端到端执行时间（单位：$\mu\text{s}$）以及每输出分块均摊到单 SM 的平均耗时。
2. 若问题规模缩小为 $M = 2048, N = 4096, K = 512$（分块尺寸不变），计算此时的 $N_{\text{tiles}}$、波次数 $W$ 与波次利用率 $\eta_{\text{wave}}$，并解释为何此时仅靠持久化内核仍无法消除波次量化损失。

**解答**：

1. **端到端耗时与单 SM 分块均摊耗时反算**：
   总浮点运算量：
   $$\text{FLOPs} = 2 \times 8192 \times 8192 \times 512 = 6.8719 \times 10^{10}\text{ FLOPs} = 68.719\text{ GFLOPs}$$
   - `nonpersistent` 耗时：
     $$T_{\text{non}} = \frac{68.719 \times 10^9}{615.86 \times 10^{12}} \approx \mathbf{111.58\;\mu\text{s}}$$
   - `pipelined` 耗时：
     $$T_{\text{pipe}} = \frac{68.719 \times 10^9}{993.50 \times 10^{12}} \approx \mathbf{69.17\;\mu\text{s}}$$
   两者相差 $\Delta T = 42.41\;\mu\text{s}$。在 $W = \lceil 2048 / 148 \rceil = 14$ 轮满载波次下，单 SM 每分块耗时从 $111.58 / 14 \approx 7.97\;\mu\text{s}$ 压缩至 $69.17 / 14 \approx 4.94\;\mu\text{s}$——也就是说，在 $K=512$（仅 8 次 $K$ 迭代）时，非持久化内核有高达 **$38\%$ 的单分块时间完全浪费在 CTA 启动/退出屏障、冷启动 Prologue 与串行 Epilogue 上**！

2. **小矩阵波次量化计算**：
   $$N_{\text{tiles}} = \frac{2048}{128} \times \frac{4096}{256} = 16 \times 16 = 256$$
   在 $N_{\text{SM}} = 148$ 的 GPU 上：
   $$W = \left\lceil \frac{256}{148} \right\rceil = 2, \qquad \eta_{\text{wave}} = \frac{256}{148 \times 2} = \mathbf{86.49\%}$$
   此时 108 个 SM 执行 2 个分块，其余 40 个 SM 仅执行 1 个分块后即陷入空转。由于持久化内核依然以完整的 $(B_M, B_N)$ 输出分块为调度粒度，无法把同一个输出分块的 $K$ 维拆给空闲 SM，因此无法消除此类尾波量化损失；要突破这一限制，需要采用 **Stream-K**（沿 $K$ 维跨 SM 切分并归约）或缩小 $(B_M, B_N)$ 增大 $N_{\text{tiles}}$。
{% enddetails %}

{% details 深度推导 2：`STEALB` 在 `num_buffers=3` 时的冲突验证与源码第 692 行谓词陷阱分析 %}
**题目**：
1. 在 `persistent_matmul_pipelined` 中，宿主机设置了 `stealb = num_buffers == 4`。如果我们在 `(BLOCK_M, BLOCK_N, BLOCK_K) = (128, 256, 64)` 下强行把 `num_buffers = 3` 与 `STEALB = True` 组合（即 `b_bufs` 有 $3 + 1 = 4$ 个槽位），收尾借用 2 个 $B$ 槽位是否依然安全？请给出模运算证明。
2. 仔细阅读官方源码 `persistent_matmul_pipelined_kernel` 的第 686–693 行：
   ```python
   pred = idx < num_tiles
   for ki in gl.static_range(0, BLOCK_K * (num_buffers - 2), BLOCK_K):
       producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, ki, bars, a_bufs, b_bufs, STEALB,
                                     num_buffers, pred)
       consumer, mma = issue_mma_stealb(consumer, mma, bars, a_bufs, b_bufs, STEALB, num_buffers)
   k = BLOCK_K * (num_buffers - 2)
   producer = issue_loads_stealb(producer, a_desc, b_desc, off_m, off_n, k, bars, a_bufs, b_bufs, STEALB,
                                 num_buffers)
   ```
   注意最后一次 `issue_loads_stealb`（第 692 行）**没有传入 `pred`**！请分析当处理完当前 SM 最后一个分块（`idx == num_tiles`）时，为什么这行代码不会引发显存越界崩溃（Illegal Memory Access）或破坏正确性，但同时潜藏什么工程隐患？

**解答**：

1. **`num_buffers = 3, STEALB = True` 的模 4 安全验证**：
   - `b_bufs` 总槽位数为 $3 + 1 = 4$；
   - 融合序言为 Tile $t+1$ 预发射了 $S - 1 = 3 - 1 = 2$ 次 TMA 加载，分别占据 `b_bufs[(P_0 - 2) % 4]` 与 `b_bufs[(P_0 - 1) % 4]`；
   - Epilogue 借用 `b_bufs[P_0 % 4]` 与 `b_bufs[(P_0 + 1) % 4]`；
   - $\{P_0 - 2, P_0 - 1, P_0, P_0 + 1\} \bmod 4$ 恰好构成模 4 的完系，4 个槽位依然**两两互异、无写冲突**！
   - 那么为何宿主机只在 `num_buffers == 4` 时开启 `stealb`？因为当 `num_buffers == 3` 时，独立分配 `c_smem` 总共仅需 $3 \times 48 + 64 = 208\text{ KB} \le 228\text{ KB}$，无需借用 `b_bufs`，从而省去了 `splitn` 切分与额外的 `b_bufs` 等待约束（在 `not STEALB` 路径下，`tma.store_wait` 只需等到下一轮 Epilogue 写 `c_smem` 之前，而不必阻塞 Tile $t+1$ 的第 1 次稳态 TMA 加载，重叠窗口反而更大！）。

2. **第 692 行遗漏 `pred` 的硬件行为与隐患分析**：
   - **为何不崩溃**：TMA 硬件加载原语（`tma.async_load`）具备**原生硬件越界填充（Hardware OOB Zero-Fill）**能力——即便 `idx == num_tiles` 导致 `scheduler.get_tile(idx)` 计算出的 `(off_m, off_n)` 超出矩阵边界 $(M, N)$，TMA 单元也不会触发段错误，而是自动向目标共享内存填充 0 并完成 `mbarrier` 事务；且该分块循环随即退出，加载到 `a_bufs`/`b_bufs` 的无效数据永远不会被消费，因此数值正确性不受影响。
   - **工程隐患**：这属于上游教程代码中的一处轻微遗漏（应显式传入 `pred`）：
     1. 若 `idx == num_tiles` 对应的坐标恰好仍落在矩阵有效范围内（例如 `PersistentTileScheduler` 中非末尾 SM 的 `pid_end` 恰好是下一个 SM 的合法 `pid_start`！），则会发起一次**多余的真实 DRAM/L2 读流量**，浪费带宽并污染 L2 缓存；
     2. 此外，最后一次无谓词加载还会启动一次未配对的 `mbarrier.expect` 与 TMA 写入，虽不影响内核退出，但在严格验证或复用持久化状态时不够整洁。工程实践中应统一传入 `pred` 彻底屏蔽尾轮多余加载。
{% enddetails %}

{% details 深度推导 3：为 Blackwell 设计双缓冲 TMEM 累加器封装 `MMAv5DoubleBuf` %}
**题目**：
在 `07-persistence.py` 中，`MMAv5` 只分配了 1 份 `acc_tmem`（128 KB）与 1 个 `bar`。请设计一个面向 Blackwell 的双缓冲 TMEM 封装 `MMAv5DoubleBuf`，使得在 `BLOCK_M = 128, BLOCK_N = 128`（总 TMEM 占用 $2 \times 64 = 128\text{ KB} \le 256\text{ KB}$）或 `BLOCK_M = 128, BLOCK_N = 256`（总 TMEM 占用 $2 \times 128 = 256\text{ KB}$）下，允许 Tile $t+1$ 的 `tcgen05_mma` 在 Tile $t$ 的 Epilogue 尚未释放 `acc_tmem[t & 1]` 时即刻写入 `acc_tmem[(t+1) & 1]`。写出核心数据结构、同步协议（两个 `mbarrier` 数组）与状态流转逻辑。

**解答**：

1. **双缓冲片上资源分配**：
   - **TMEM 槽位数组**：分配 2 份独立累加器（或沿列拼接后按 `slice(0, BLOCK_N)` / `slice(BLOCK_N, BLOCK_N)` 切分，分别占 0..255 列与 256..511 列）：
     - `acc_tmem[0]`、`acc_tmem[1]`；
   - **双向 `mbarrier` 数组（每组 2 个槽位）**：
     - `mma_done_bars[2]`：由 MMA 线程通过 `tcgen05_commit(mma_done_bars[slot])` 触发，通知 Epilogue “该槽位上的整个 $K$ 维累加已全部完成，可以安全从 TMEM 读取”；
     - `epi_done_bars[2]`：由 Epilogue 线程在完成 `acc_tmem[slot].load()` 后通过 `mbarrier.arrive(epi_done_bars[slot])` 触发，通知 MMA “该槽位数据已拷出至寄存器，可以安全覆写下一个 Tile”。

2. **关键相位初始化与状态流转伪代码（Gluon 风格）**：
   ```python
   @gluon.aggregate
   class MMAv5DoubleBuf:
       acc_tmems: tuple          # (acc_tmem_0, acc_tmem_1)
       mma_done_bars: gl.shared_memory_descriptor  # shape [2, 1]
       epi_done_bars: gl.shared_memory_descriptor  # shape [2, 1]
       tile_cnt: gl.tensor       # 当前 MMA 正在写的逻辑 Tile 编号 (0, 1, 2, ...)
       use_acc: gl.tensor        # False 表示当前 Tile 首拍覆盖清零

       @gluon.jit
       def begin_tile(self):
           slot = self.tile_cnt & 1
           # 第 0、1 个 Tile 无需等待 Epilogue；从第 2 个 Tile 起等待上一轮同槽位读出完毕
           # 等价相位：前两轮直接跳过，或初始化时预 arrive epi_done_bars[0..1]
           if self.tile_cnt >= 2:
               phase = ((self.tile_cnt - 2) // 2) & 1
               mbarrier.wait(self.epi_done_bars.index(slot), phase)
           return MMAv5DoubleBuf(self.acc_tmems, self.mma_done_bars,
                                 self.epi_done_bars, self.tile_cnt, gl.to_tensor(False))

       @gluon.jit
       def issue_k_step(self, a, b):
           slot = self.tile_cnt & 1
           acc = self.acc_tmems[0] if slot == 0 else self.acc_tmems[1]
           tcgen05_mma(a, b, acc, use_acc=self.use_acc)
           return MMAv5DoubleBuf(self.acc_tmems, self.mma_done_bars,
                                 self.epi_done_bars, self.tile_cnt, gl.to_tensor(True))

       @gluon.jit
       def commit_tile(self):
           # 整个 K 循环结束后仅 commit 一次 Tile 级完成信号！
           slot = self.tile_cnt & 1
           tcgen05_commit(self.mma_done_bars.index(slot))
           return MMAv5DoubleBuf(self.acc_tmems, self.mma_done_bars,
                                 self.epi_done_bars, self.tile_cnt + 1, gl.to_tensor(False))
   ```

3. **性能收益要点**：
   - **消除累加器排空停顿**：`commit_tile()` 发出后，MMA Warp 立即调用下一轮 `begin_tile()` 切换到 `slot ^ 1`，无需等待 `acc_tmem[slot].load()` 完成；
   - **减少 `tcgen05_commit` 开销**：若配合操作数消费屏障（`tmem` 写与 `smem` 读分离），甚至只需在每个 $K$ 步按需同步操作数释放，在 $K$ 结束时发一次 `mma_done_bars` 即可触发 Epilogue Warp 并行执行 TMEM 读出、FP32$\to$FP16 转换与 TMA Store，这正是 Blackwell 逼近 cuBLAS 1500+ TFLOPS/s 的核心基石。
{% enddetails %}
