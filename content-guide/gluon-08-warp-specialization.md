在 NVIDIA Hopper（`sm_90`）与 Blackwell（`sm_100`）架构上，单靠传统的**同构 Warp 软件流水线（Homogeneous Software Pipelining）**或提高**多 CTA 占用率（Occupancy > 1）**已无法触及 Tensor Core 与 HBM3e 的硬件极限——持久化大 Tile GEMM 会把 SM 的共享内存（SMEM，228 KB）与张量内存（TMEM，256 KB）几乎占满，强制内核以 `Occupancy = 1` 运行。**Warp 特化（Warp Specialization）**通过将同一个 CTA 内的不同 Warp 划分为专职的**生产者（TMA Load）**、**发射者（MMA Issue）**与**消费者（Compute / Epilogue）**，并结合硬件级**动态寄存器重分配（`setmaxnreg.dec` / `setmaxnreg.inc`）**与**双屏障环形队列（Dual-Barrier Ring Buffer）**，彻底消除了跨阶段指令发射阻塞，让 Blackwell 持久化 `tcgen05` GEMM 的实测算力一举逼近 cuBLAS 的 **99.3%**（1291.56 vs. 1301.11 TFLOPS）。

---

## 1. 全栈定位：为什么解耦 TMA / MMA / Epilogue 能消除发射停顿？

在前置教程（`03-async-copy`、`04-tma`、`07-persistence`）中，我们通过**单角色软件流水线**与**多 CTA 占用率**两种手段隐藏延迟，但二者在现代 Hopper/Blackwell 旗舰算子中都会撞上硬性的微架构天花板：

| 并发范式 | 资源共享能力 | 延迟隐藏机制 | 核心微架构瓶颈 |
| :--- | :--- | :--- | :--- |
| **多 CTA 占用率（Occupancy > 1）** | 独立 CTA 彼此不可见，无法共享 SMEM/TMEM，无法协调硬件单元争抢 | SM 调度器在不同 CTA 的 Warp 间切换 | 高算力 GEMM 的大 Tile（如 `128x256x64`）几乎吃满 SMEM（208 KB）与 TMEM（256 KB），硬件上**只能以 `Occupancy = 1` 运行**，彻底失去 CTA 间切换空间 |
| **单角色软件流水线（Homogeneous Pipelining）** | CTA 内所有 Warp 共享 SMEM，但执行**同一条指令流** | 依靠静态展开与 SASS 指令交织重叠 Async Load 与计算 | 1. **记分牌级联停顿（Scoreboard Stall）**：一旦 Warp 在 `mbarrier.wait` 或长延迟 Epilogue（FP32$\to$FP16、SMEM 写回）上阻塞，整条流水线停止向前发射新的 TMA Load 或 MMA；<br>2. **寄存器峰值叠加**：同一 Warp 同时承载 TMA 地址、主循环与 Epilogue 状态，极易触发寄存器溢出（Register Spilling）；<br>3. **过度依赖易碎的 SASS 交织** |
| **CTA 内 Warp 特化（Warp Specialization）** | CTA 内所有 Warp 共享 SMEM、TMEM 与 `mbarrier`，但**各分区执行独立指令流** | 将 TMA Load、MMA Issue、Epilogue 拆至独立 Warp，由 SM 四个子分区（SMSP）的硬件 Warp 调度器**动态重叠发射** | 引入 `mbarrier` 同步开销、环形缓冲区 SMEM 需求，以及非对称寄存器配额管理复杂度 |

从单个 SM 内部硬件流水线的视角来看，一次迭代的关键路径总延迟可拆解为：
- **单角色同构流水线**：由于 Load、MMA、Epilogue 的发射指令串行混排在同一批 Warp 的指令窗口内，任何非异步操作（如 FP32 累加器读取、降精度转换、SMEM 写回）都会直接拉长主循环发射周期，产生**Tile 切换气泡（Epilogue Bubble）**：
  $$T_{\text{tile}}^{\text{homo}} \approx \max\!\left(T_{\text{TMA}},\; T_{\text{MMA}}\right) + T_{\text{epilogue}} + T_{\text{stall}}$$
- **Warp 特化三级解耦流水线**：TMA Load 分区、MMA Issue 分区、Epilogue 分区分别只保留极短的专职关键路径，硬件 Warp 调度器在任意时钟周期都可以无阻塞地把就绪的 TMA 指令送入 TMA 引擎、把 `tcgen05` 指令送入 Tensor Core、把 Epilogue 转换与存储指令送入 FP32/LSU 管线。配合双缓冲 TMEM 累加器，上一个 Tile 的 Epilogue 与当前 Tile 的 MMA 主循环彻底重叠：
  $$T_{\text{tile}}^{\text{ws}} \approx \max\!\left(T_{\text{TMA}},\; T_{\text{MMA}},\; T_{\text{epilogue}}\right)$$

这正是教程中点出的核心架构洞察：**Warp 特化本质上是在单个 CTA 内“把多个彼此协同的程序融合进同一个内核”，让它们显式共享片上存储并精准编排硬件功能单元。**

---

## 2. 硬件微架构深度拆解：Warpgroup 与动态寄存器重分配（`setmaxnreg`）

传统 GPU 编译器（Ampere 及以前）在内核启动时为 CTA 内的**每一个线程分配完全相同数量的静态寄存器**。这在 Warp 特化场景下会引发灾难性的资源错配：
- TMA Load 分区与 Blackwell MMA Issue 分区只处理标量循环变量、缓冲区索引和描述符地址，实际只需要 **24–40 个寄存器/线程**；
- Compute / WGMMA / Epilogue 分区需要暂存大块张量分片与降精度中间值，动辄需要 **200–255 个寄存器/线程**。

如果按“平均主义”分配，假设 CTA 有 12 个 Warp（384 线程），在每 SM 固定 **65,536 个 32-bit 寄存器（256 KB）** 的硬上限下，每个线程最多只能分到：

$$R_{\text{uniform}} = \left\lfloor \frac{65{,}536}{384} \right\rfloor_{\text{align 8}} = 168\ \text{regs/thread}$$

这既让仅需 24–40 个寄存器的 Producer 浪费了超过 $75\%$ 的物理寄存器，又把急需 232 个寄存器的 Consumer 逼进了 Local Memory 溢出深渊！

### 2.1 Hopper / Blackwell 动态寄存器重分配原语

从 Hopper（`sm_90`）起，NVIDIA 引入了 **Warpgroup（连续 4 个 Warp = 128 线程）** 粒度的动态寄存器重分配硬件机制，对应两条 PTX 同步指令：

| PTX 指令 | 执行主体 | 硬件微架构行为 | 典型配额值 |
| :--- | :--- | :--- | :---: |
| `setmaxnreg.dec.sync.aligned.u32 imm` | 轻量级工作分区（Producer / Load / MMA Issue） | Warpgroup 内 128 线程同步，将自身最大寄存器配额**主动削减**至 `imm`（最小 `24`，8 的倍数），多余寄存器立即归还给 SM 的硬件寄存器池 | `24` 或 `40` |
| `setmaxnreg.inc.sync.aligned.u32 imm` | 重状态默认分区（Consumer / WGMMA / Epilogue） | Warpgroup 内 128 线程阻塞等待，直到 SM 硬件寄存器池中有足够空闲寄存器，随后**动态扩容**自身配额至 `imm`（硬件上限 `255`，按 8 对齐常用 `232`/`240`） | `232` 或 `240` |

### 2.2 精确算术推导：65,536 寄存器池的完美拼图

#### 案例 A：经典 Hopper/Blackwell 3-Warpgroup 非对称预算（40 vs. 232）
考虑一个经典的 12-Warp（3 Warpgroups = 384 线程）Warp 特化内核，包含 1 个 Producer Warpgroup（每线程 `40` 寄存器）与 2 个 Consumer Warpgroup（每线程 `232` 寄存器）：

$$R_{\text{Producer}} = 4 \times 32 \times 40 = 5{,}120$$

$$R_{\text{Consumer}} = 8 \times 32 \times 232 = 59{,}392$$

$$R_{\text{total}} = 5{,}120 + 59{,}392 = \mathbf{64{,}512} \le 65{,}536\quad (\text{SM 寄存器利用率 } 98.4\%)$$

相比无重分配时的 `168 regs/thread`，动态重分配在**零增加总寄存器预算**的前提下，直接为每个 Consumer 线程多挤出了 **$+64$ 个物理寄存器（$+38.1\%$）**！

#### 案例 B：`08-warp-specialization.py` 中 `gl.warp_specialize` 的配额核算
在 Gluon 中，调用：
```python
gl.warp_specialize([
    (default_fn, default_args),
    (worker_fn_1, worker_args_1),
    (worker_fn_2, worker_args_2),
], worker_num_warps, worker_num_regs)
```
编译器遵循如下三条硬性硬件规则：
1. **Warpgroup 向上取整规则**：硬件寄存器重分配只能按 **Warpgroup（4 个连续 Warp）** 为单位操作。因此，所有工作分区的总 Warp 数会被打包并向上取整到 4 的倍数：
   $$W_{\text{workers\_padded}} = 4 \cdot \left\lceil \frac{\sum_k \text{worker\_num\_warps}[k]}{4} \right\rceil$$
   在教程的两个内核中，`worker_num_warps = [1, 1]`，虽然只声明了 2 个工作 Warp，但物理上会占据 **1 个完整的 Warpgroup（4 个 Warp）**（其中 2 个 Warp 处于空闲填充态），因此 CTA 总 Warp 数为：
   $$W_{\text{total}} = \text{num\_warps} + W_{\text{workers\_padded}} = \text{num\_warps} + 4$$
2. **启动器 `maxnreg` 决定 CTA 初始总寄存器池**：
   启动器传入的 `maxnreg`（若不显式指定，Warp 特化内核默认假设 `maxnreg = 256`）决定了 CUDA 驱动为该 CTA 静态预留的初始物理寄存器总量：
   $$R_{\text{CTA}} = \text{maxnreg} \times W_{\text{total}} \times 32 = \text{maxnreg} \times (\text{num\_warps} + 4) \times 32$$
3. **默认分区接管全部“剩余寄存器”**：
   当工作分区 Warpgroup 通过 `setmaxnreg.dec` 降至 `24` 寄存器/线程后，默认分区（`num_warps` 个 Warp）通过 `setmaxnreg.inc` 获得的单线程最大寄存器上限为：
   $$R_{\text{default/thread}} = \min\!\left(255,\; \left\lfloor \frac{R_{\text{CTA}} - R_{\text{workers}}}{32 \cdot \text{num\_warps}} \right\rfloor_{\text{align 8}}\right)$$

将公式代入教程中的两个实战内核，结果一目了然：

| 内核 | `num_warps`（Default） | `worker_num_warps`（取整后） | `worker_num_regs` | 启动 `maxnreg` | CTA 预留总寄存器 $R_{\text{CTA}}$ | 理论最高 Occupancy | Default 每线程可得寄存器 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`elementwise_add_warp_specialized`** | 4 | `[1, 1]` $\to$ 4 | `[24, 24]` | **128**（显式指定） | $128 \times 8 \times 32 = \mathbf{32{,}768}$ | **2 CTAs/SM** | $(32768 - 128 \times 24)/128 = \mathbf{232}$ |
| **`elementwise_add`（若漏设 `maxnreg`）** | 4 | `[1, 1]` $\to$ 4 | `[24, 24]` | **256**（默认值） | $256 \times 8 \times 32 = \mathbf{65{,}536}$ | **1 CTA/SM（腰斩！）** | 上限 **255** |
| **`matmul_warp_specialized`（Blackwell）** | 4（Epilogue） | `[1, 1]` $\to$ 4（Load+MMA） | `[24, 24]` | **256**（持久化独享） | $256 \times 8 \times 32 = \mathbf{65{,}536}$ | **1 CTA/SM（设计目标）** | 上限 **255**（完美支撑 TMEM Epilogue） |

<div class="callout" markdown="1">
**为什么 Blackwell `tcgen05` GEMM 的 MMA 分区只需要 1 个 Warp、24 个寄存器，而 Hopper `WGMMA` 需要 2 个 Consumer Warpgroup（8 Warps、232 寄存器）？**

这是 Hopper 到 Blackwell 最深刻的微架构代差：
- 在 **Hopper（`sm_90`）** 上，`wgmma.mma_async` 必须由整个 Warpgroup（4 个 Warp）协同发射，且 FP32 累加器直接驻留在通用寄存器文件（RMEM）中，因此通常需要 1 个 Producer Warpgroup（40 regs）+ 2 个 Consumer Warpgroup（232 regs）构成 12-Warp 配置；
- 在 **Blackwell（`sm_100`）** 上，`tcgen05_mma` 是**单线程发射、单 Warp 驱动**的异步指令，且 FP32 累加器彻底迁移至专用的 **256 KB 张量内存（TMEM）** 中！因此 MMA 发射分区彻底轻量化为 1 个仅需 **24 个寄存器** 的标量 Warp，与 1 个 Load Warp 打包进同一个 Worker Warpgroup，把全部 4 个高寄存器 Default Warp 留给重负载的 Epilogue 写回！
</div>

---

## 3. 双屏障生产者-消费者环形队列（Dual-Barrier Ring Buffer）

为了在两个独立执行的 Warp 分区（Producer 与 Consumer）之间无锁、高吞吐地传递 $S$ 个共享缓冲区槽位（`bufs[0..S-1]`），单组屏障是不够的——如果只有 `ready_bars`，Producer 不知道 Consumer 何时读完旧数据，下一轮写入会直接踩踏正在被消费的数据（WAR 冒险）。

因此，Warp 特化的标准同步范式是**双屏障环形队列**：为每个缓冲区槽位 $s \in \{0, \dots, S-1\}$ 配对分配两枚硬件 `mbarrier`：
- **`empty_bars[s]`（空槽屏障）**：由 **Consumer 到达（Arrive）**，由 **Producer 等待（Wait）**，表示“槽位 $s$ 的旧数据已被消费完毕，可以安全覆写”。
- **`ready_bars[s]`（就绪屏障，亦称 `full_bars[s]`）**：由 **Producer 到达（Arrive / TMA Tx Complete / `tcgen05_commit`）**，由 **Consumer 等待（Wait）**，表示“槽位 $s$ 的新数据已完全落盘，可以安全读取”。

通过下面的交互式流水线模拟器，直观体验 Warp 特化下的多级环形缓冲区状态流转、双屏障相位翻转与跨分区指令重叠：

<div data-widget="triton-gluon-pipeline"></div>

### 3.1 相位翻转数学原理：为什么 `empty_bars` 必须从 `phase ^ 1`（相位 1）开始等待？

NVIDIA 硬件 `mbarrier` 内部维护一个 1-bit 的**当前相位位（Current Phase Bit）** $P_{\text{hw}} \in \{0, 1\}$ 以及到达/事务计数器。
- 当调用 `mbarrier.init(bar, count=C)` 时，硬件将 `bar` 初始化为 **$P_{\text{hw}} = 0$（进行中）**，这意味着其对偶相位 **$1$ 已经处于“已完成（Complete）”状态**。
- `mbarrier.wait(bar, expected_phase)` 的精确硬件语义是：**阻塞当前线程，直到 `bar` 的 `expected_phase` 阶段彻底完成（即硬件相位已翻转脱离 `expected_phase`）**。
  - 若此时 $P_{\text{hw}} \ne \text{expected\_phase}$，说明 `expected_phase` 早已完成，`wait` **立即零周期返回**！
  - 若此时 $P_{\text{hw}} == \text{expected\_phase}$，线程进入低功耗阻塞态，直到到达计数与预期事务字节数（`tx_count`）双双归零，硬件自动将 $P_{\text{hw}} \leftarrow P_{\text{hw}} \oplus 1$，随即唤醒等待线程。

设缓冲区深度为 $S$（`num_buffers`），在第 $i$ 次迭代（$i = 0, 1, 2, \dots$）中，槽位索引与圈数奇偶相位定义为：

$$\text{idx}(i) = i \bmod S, \qquad \phi(i) = \left\lfloor \frac{i}{S} \right\rfloor \bmod 2$$

对应的等效状态机即源码中的 `@gluon.aggregate class Counter`：每调用 `next()` 将 `index` 加 1，当 `index == S` 发生回绕（`rollover`）时重置 `index = 0` 并翻转 `phase ^= 1`。

下面以 $S = 2$（双缓冲）为例，逐拍追踪 `empty_bar` 与 `ready_bar` 在前 5 轮迭代中的硬件状态变迁：

| 迭代 $i$ | 槽位 `idx` | 圈相位 $\phi(i)$ | Producer 等待 `empty_bar[idx]` 传入相位 | Producer 行为（是否阻塞？） | Consumer 等待 `ready_bar[idx]` 传入相位 | Consumer 完成消费后对 `empty_bar[idx]` 触发的硬件相位翻转 |
| :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **0** | 0 | 0 | $\phi \oplus 1 = \mathbf{1}$ | $P_{\text{hw}}=0 \ne 1$：**立刻通过！** 发起 TMA Load 0 | $\phi = \mathbf{0}$ | 消费完 0 后 `arrive` $\Rightarrow$ `empty[0]`: $P_{\text{hw}}: 0 \to 1$ |
| **1** | 1 | 0 | $\phi \oplus 1 = \mathbf{1}$ | $P_{\text{hw}}=0 \ne 1$：**立刻通过！** 发起 TMA Load 1 | $\phi = \mathbf{0}$ | 消费完 1 后 `arrive` $\Rightarrow$ `empty[1]`: $P_{\text{hw}}: 0 \to 1$ |
| **2** | 0 | 1 | $\phi \oplus 1 = \mathbf{0}$ | 若 Consumer 未消费完 0，则 $P_{\text{hw}}=0 == 0$ **阻塞**；消费完后 $P_{\text{hw}}=1 \ne 0$ 放行！ | $\phi = \mathbf{1}$ | 消费完 2 后 `arrive` $\Rightarrow$ `empty[0]`: $P_{\text{hw}}: 1 \to 0$ |
| **3** | 1 | 1 | $\phi \oplus 1 = \mathbf{0}$ | 等待 `empty[1]` 完成 Phase 0（即迭代 1 消费完）后放行 | $\phi = \mathbf{1}$ | 消费完 3 后 `arrive` $\Rightarrow$ `empty[1]`: $P_{\text{hw}}: 1 \to 0$ |
| **4** | 0 | 0 | $\phi \oplus 1 = \mathbf{1}$ | 等待 `empty[0]` 完成 Phase 1（即迭代 2 消费完）后放行 | $\phi = \mathbf{0}$ | 消费完 4 后 `arrive` $\Rightarrow$ `empty[0]`: $P_{\text{hw}}: 0 \to 1$ |

可以看到：
- **冷启动第 0 圈（$i < S$）**：Producer 无需 Consumer 预先发送任何冗余 `arrive`，仅凭等待相位取反（`phase ^ 1` 或 `Counter.create(1, S)`）就能一口气将全部 $S$ 级管道填满；
- **稳态循环（$i \ge S$）**：每一圈 Producer 等待的恰恰是**上一圈 Consumer 在该槽位触发翻转前的旧相位**，严格保证最多 $S$ 步的超前预取（Prefetch Distance $= S$），彻底杜绝覆盖未消费数据。

### 3.2 两种硬件到达（Arrival）语义与 `count` 设定辨析

观察本教程源码中的三类 `mbarrier` 到达调用，它们分别对应 Hopper/Blackwell 上三种不同的硬件信号通路：

1. **TMA 事务字节到达（`mbarrier.expect` + `tma.async_load`）**：
   ```python
   mbarrier.expect(load_ready_bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)
   tma.async_load(a_desc, [xoff, yoff], load_ready_bar, a_buf)
   tma.async_load(b_desc, [xoff, yoff], load_ready_bar, b_buf)
   ```
   `load_ready_bar` 初始化为 `count=1`。`mbarrier.expect` 在底层对应 PTX `mbarrier.arrive.expect_tx`，由选举出的单个代表线程执行两件事：（1）将 `tx_count` 增加 `nbytes(A) + nbytes(B)`；（2）消耗掉 1 次线程到达计数（使线程计数归 0）。随后两条 `tma.async_load` 异步执行，每当 TMA 引擎把数据写入 SMEM，硬件自动扣减 `tx_count`；当两个张量块**全部字节落盘**、`tx_count` 归 0 时，`load_ready_bar` 自动翻转相位，唤醒消费者！
2. **Tensor Core 异步管线提交（`tcgen05_commit`）**：
   ```python
   tcgen05_mma(a_buf, b_buf, acc_buf, use_acc=use_acc)
   tcgen05_commit(load_empty_bar)
   ```
   `tcgen05_mma` 发射后立即返回，并不阻塞 MMA Warp。紧随其后的 `tcgen05_commit(load_empty_bar)` 将一条硬件完成追踪指令压入 Tensor Core 异步队列：当 Tensor Core 真正读完 `a_buf` 与 `b_buf` 后，**由硬件异步对 `load_empty_bar` 执行 1 次 Arrive**。同理，整个 $K$ 循环结束后调用 `tcgen05_commit(acc_ready_bar)`，待整块 FP32 累加结果写入 TMEM 后由硬件异步唤醒 Epilogue 分区。
3. **通用分区显式到达（`mbarrier.arrive(bar, count=1)`）与多 Warp 消费者计数语义**：
   在原生 PTX/CUTLASS 中，如果一个消费者分区包含 $W_c$ 个 Warp（$32 W_c$ 个线程）各自并行读取 `a_buf` 的不同分片，那么在**最后一个消费者线程**完成读取前，都不能放行 Producer 覆写 `a_buf`。因此原生实现有两种等价写法：
   - **法一（多到达计数）**：初始化 `empty_bar` 为消费者总线程数 `count = 32 * W_c`（或每 Warp 选 1 线程到达，`count = W_c`），每个消费者线程/Warp 读完后直接 `mbarrier.arrive`；
   - **法二（分区内同步 + 单代表到达）**：在 Gluon 的高层抽象中，当整个多 Warp 分区统一调用 `mbarrier.arrive(load_empty_bar, count=1)` 时，编译器会在降低到 PTX 时自动保证分区内所有 Warp 均已完成前述共享内存加载（插入分区级 `bar.sync` 并选举单线程提交 `arrive`，或等价地将计数扩展匹配分区线程数），从而让上层 Gluon 代码统一以简洁的 `count=1` 编写，避免手写容易出错的硬编码线程总数。

### 3.3 跨分区必须插入 `fence_async_shared()` 的内存一致性根源

在 Hopper/Blackwell 上，共享内存存在两套独立的硬件访存代理（Memory Proxy）：
- **Generic Proxy（通用代理）**：常规 CUDA 线程执行的 `ld.shared`（`smem.load()`）与 `st.shared`（`smem.store()`）；
- **Async Proxy（异步代理）**：TMA 硬件引擎执行的 `cp.async.bulk.tensor`（`tma.async_load` / `tma.async_store`）。

**关键硬件陷阱**：`mbarrier.arrive` 与 `mbarrier.wait` **仅建立执行先后顺序，并不自动刷新 Generic Proxy 与 Async Proxy 之间的写缓冲区或读完成队列**！哪怕两次访存位于完全不同的 Warp 分区且已经被 `mbarrier` 严格串行化，仍必须显式插入 `fence_async_shared()`（PTX `fence.proxy.async.shared::cta`）：

| 数据流方向 | 风险类型 | 合法的跨分区排序链 |
| :--- | :---: | :--- |
| **Generic Store $\to$ TMA Store**（如 `compute_partition` $\to$ `store_partition`，或 `epilogue` 内 `acc_smem.store` $\to$ `tma.async_store`） | **RAW 脏读**：TMA 引擎可能读到尚未从通用写队列刷入 SMEM 的陈旧字节 | `smem.store(val)` $\to$ **`fence_async_shared()`** $\to$ `mbarrier.arrive(ready)` $\to$ `mbarrier.wait(ready)` $\to$ `tma.async_store(...)` |
| **Generic Load $\to$ TMA Load**（如 `compute_partition` $\to$ `load_partition` 复用 `a_buf`/`b_buf`） | **WAR 提前覆写**：通用读指令的流水线尚未把旧值真正取回寄存器，TMA 已把下一轮新数据写坏该地址 | `val = smem.load()` $\to$ **`fence_async_shared()`** $\to$ `mbarrier.arrive(empty)` $\to$ `mbarrier.wait(empty)` $\to$ `tma.async_load(...)` |

---

## 4. Blackwell Warp 特化持久化 `tcgen05` GEMM 全景架构剖析

下面我们将教程第二部分的 `matmul_warp_specialized_kernel`（`BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, num_buffers=4, SUBTILE_FACTOR=4, num_warps=4`）完整映射到 Blackwell 单 SM 物理微架构上。

### 4.1 Blackwell 单 SM Warp 特化架构与数据流图

```text
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║             NVIDIA Blackwell SM (Occupancy = 1 Persistent CTA, 8 Warps = 256T)           ║
║             Total SM Register File: 65,536 x 32-bit  |  SMEM: 228 KB  |  TMEM: 256 KB    ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                          ║
║  ┌──────────────────────────────────────┐    ┌────────────────────────────────────────┐  ║
║  │  Worker Warpgroup (Warps 4..7, 128T) │    │  Default Warpgroup (Warps 0..3, 128T)  │  ║
║  │  PTX: setmaxnreg.dec.sync 24         │    │  PTX: setmaxnreg.inc.sync 255          │  ║
║  │  (3,072 regs total)                  │    │  (up to 32,640 regs; zero spill!)      │  ║
║  │                                      │    │                                        │  ║
║  │  [Warp 4] matmul_load_partition      │    │  [Warps 0..3] matmul_epilogue_partition│  ║
║  │   • SchedulerImpl (Grouped Tile)     │    │   • SchedulerImpl (exact same order)   │  ║
║  │   • wait(load_empty[s], phase)       │    │   • wait(acc_ready[a], phase)          │  ║
║  │   • expect(load_ready[s], 48 KB)     │    │   • acc = acc_bufs[a].load()  (TMEM)   │  ║
║  │   • tma.async_load(A, B -> SMEM[s])  │    │   • _split_n(acc, 4) -> 4x [128, 64]   │  ║
║  │                                      │    │   • for i in 0..3:                     │  ║
║  │  [Warp 5] matmul_mma_partition       │    │       cast FP32->FP16 (overlap wait)   │  ║
║  │   • wait(acc_empty[a], phase)        │    │       tma.store_wait(0)                │  ║
║  │   • wait(load_ready[s], phase)       │    │       acc_smem.store(subtile_i)        │  ║
║  │   • tcgen05_mma(A[s], B[s], acc[a])  │    │       if i==0: arrive(acc_empty[a])    │  ║
║  │   • tcgen05_commit(load_empty[s])    │    │       fence_async_shared()             │  ║
║  │   • [end K] tcgen05_commit(acc_rdy)  │    │       tma.async_store(C, off_n+64*i)   │  ║
║  │  [Warps 6..7] Warpgroup Padding      │    │                                        │  ║
║  └──────────┬──────────────────┬────────┘    └──────────────▲───────────────┬─────────┘  ║
║             │                  │                            │               │            ║
║             ▼ (TMA Load)       ▼ (tcgen05 issue)            │ (TMEM Load)   ▼ (TMA Store)║
║  ┌──────────────────┐  ┌──────────────────────────┐  ┌──────┴────────────┐  ┌─────────┐  ║
║  │  TMA Engine (Rx) │  │   tcgen05 Tensor Core    │  │  TMEM (256 KB)    │  │ TMA(Tx) │  ║
║  │  HBM3e ──► SMEM  │  │   SMEM(A,B) ──► TMEM     │  │  Double-Buffered  │  │ SMEM──► │  ║
║  └────────┬─────────┘  └──────▲────────────┬──────┘  │  acc_bufs[0]:128KB│  │  HBM3e  │  ║
║           │                   │            └────────►│  acc_bufs[1]:128KB│  └────▲────┘  ║
║           ▼                   │                      └───────────────────┘       │       ║
║  ┌────────────────────────────┴──────────────────────────────────────────────────┴────┐  ║
║  │              Shared Memory (SMEM) Layout: 208 KB used / 228 KB limit               │  ║
║  │  • a_bufs[4 x 128 x 64 FP16]  =  64 KB   │  • load_empty_bars[4] & load_ready[4]   │  ║
║  │  • b_bufs[4 x  64 x 256 FP16] = 128 KB   │  • acc_empty_bars[2]  & acc_ready[2]    │  ║
║  │  • acc_smem[128 x 64 FP16]    =  16 KB   │    (Subtiled 1/4 Epilogue Buffer!)      │  ║
║  └────────────────────────────────────────────────────────────────────────────────────┘  ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
```

### 4.2 片上存储毫米级预算：为什么必须 `SUBTILE_FACTOR = 4`？

为了隐藏 HBM3e 访存延迟并喂饱 Blackwell `tcgen05` Tensor Core，我们希望操作数环形缓冲区深度达到 `num_buffers = 4`，同时使用双缓冲累加器将 Epilogue 完全重叠。下面精确核算 SMEM 与 TMEM 容量：

1. **SMEM 容量核算（Blackwell 上限 = 228 KB / SM）**：
   - 单级 $A$ 块大小：$128 \times 64 \times 2\text{ B} = 16\text{ KB}$
   - 单级 $B$ 块大小：$64 \times 256 \times 2\text{ B} = 32\text{ KB}$
   - 4 级操作数环形缓冲总计：
     $$\text{SMEM}_{A+B} = 4 \times (16 + 32)\text{ KB} = \mathbf{192\text{ KB}}$$
   - 留给 Epilogue 输出缓冲区 `acc_smem` 与 `mbarrier` 的剩余空间仅剩 $228 - 192 = \mathbf{36\text{ KB}}$！
   - 若直接分配完整 `[128, 256]` FP16 输出缓冲：
     $$\text{SMEM}_{\text{epi, full}} = 128 \times 256 \times 2\text{ B} = 64\text{ KB} \implies 192 + 64 = 256\text{ KB} > 228\text{ KB}\quad (\textbf{超限！})$$
   - 引入 **`SUBTILE_FACTOR = 4`** 将输出沿 $N$ 维拆分为 4 块 `[128, 64]`，复用同一块小型 `acc_smem`：
     $$\text{SMEM}_{\text{epi, sub4}} = 128 \times \frac{256}{4} \times 2\text{ B} = \mathbf{16\text{ KB}} \implies 192 + 16 = \mathbf{208\text{ KB}} \le 228\text{ KB}\quad (\textbf{完美装入！})$$
   - 同时，宿主机在创建输出 TMA 描述符 `c_desc` 时，**必须**同步把块形状设为 `[BLOCK_M, BLOCK_N // SUBTILE_FACTOR]`（即 `[128, 64]`），才能分 4 次向 `[off_m, off_n + 64 * i]` 发起合法 TMA 写回。

2. **TMEM 容量核算（Blackwell 硬件固定 256 KB / SM = 128 行 × 512 列 × 4 B）**：
   - 双缓冲 FP32 累加器 `allocate_tensor_memory(gl.float32, [2, 128, 256], tmem_layout)`：
     $$\text{TMEM}_{\text{acc}} = 2 \times 128 \times 256 \times 4\text{ B} = 262{,}144\text{ B} = \mathbf{256\text{ KB}}$$
   - 恰好 **100.0% 吃满 Blackwell 全部 512 列张量内存**（Slot 0 占第 0–255 列，Slot 1 占第 256–511 列），实现了 MMA 写 Slot `a` 与 Epilogue 读 Slot `a ^ 1` 的零冲突完全重叠。

### 4.3 Epilogue 的三处高阶编译优化细节

#### 细节 1：`_split_n` 为何必须 `reshape(M, 2, N//2).permute(0, 2, 1).split()`？
Gluon 的 `.split()` 只能沿张量的**最后一维（大小为 2）**拆分成两个张量。对于一个行内连续元素向量 $[x_0, x_1, \dots, x_{N-1}]$：
- 若错误地写成 `reshape(M, N // 2, 2).split()`：元素会被按奇偶索引交错拆成 $[x_0, x_2, x_4, \dots]$ 和 $[x_1, x_3, x_5, \dots]$，破坏了连续块语义；
- 正确写法 `reshape(M, 2, N // 2).permute(0, 2, 1).split()`：先将前半段 $[x_0, \dots, x_{N/2-1}]$ 与后半段 $[x_{N/2}, \dots, x_{N-1}]$ 置于第 1 维，再转置到最后一维后执行 `.split()`，精确得到连续的左半块与右半块！递归执行 $\log_2(4) = 2$ 次，即得 4 个严格连续的 `[128, 64]` 子块，且在 `BLOCK_M=128, num_warps=4` 布局下不引发任何跨线程 Shuffle 通信。

#### 细节 2：TMEM 加载交织与 `i == 0` 提前释放 `acc_empty_bar`
算一笔寄存器账：整个 `[128, 256]` FP32 累加器共有 $32{,}768$ 个 FP32 元素，分摊给 Default Epilogue 分区的 4 个 Warp（128 线程），**每线程独占 $32{,}768 / 128 = 256$ 个 FP32 寄存器**——光这一份张量就已超过硬件单线程 255 个寄存器的硬上限！
如果先一口气把 256 个 FP32 全部加载进寄存器再做类型转换，必然发生严重寄存器溢出（Spilling）。为此，源码将循环静态展开（`gl.static_range(4)`），并依赖 `ptxas` 后端把每个子块（64 个 FP32 $\to$ 32 个 FP16x2 寄存器）的 `tcgen05.ld`、FP32$\to$FP16 降精度（同时与前一个子块的 `tma.store_wait(0)` 重叠）以及 `st.shared` 交织调度；同时在第 1 个子块写入 `acc_smem` 后（`if i == 0:`）便发出 `mbarrier.arrive(acc_empty_bars...)`，尽量缩短 MMA 分区等待 TMEM 槽位释放的时间窗口。

#### 细节 3：`store_partition` 的 `outstanding_stores = num_buffers - 1` 软件流水线
在逐元素加法的 `store_partition` 中，为了避免每次 `tma.async_store` 后立刻同步等待 `store_wait(0)` 导致吞吐暴跌，源码令最多 `outstanding_stores = num_buffers - 1` 个 TMA 写回保持在途（In-Flight）：
```python
tma.async_store(c_desc, [xoff, yoff], c_buf)
tma.store_wait(outstanding_stores, deps=[c_bufs])
c_empty_bar = c_empty_bars.index((i - outstanding_stores) % num_buffers)
mbarrier.arrive(c_empty_bar, count=1, pred=i >= outstanding_stores)
```
`tma.store_wait(k)` 的含义是：“阻塞直到尚未读完 SMEM 的在途 TMA Store 数量 $\le k$”。由于此时刚发射了第 $i$ 次写回，当在途数 $\le \text{outstanding\_stores}$ 时，说明第 $i - \text{outstanding\_stores}$ 次写回（及其之前的所有写回）**已经安全读完对应的 `c_buf`**，于是即可通过谓词 `pred = i >= outstanding_stores` 精确通知对应的 `c_empty_bar` 释放该槽位给 `compute_partition` 复用！

### 4.4 Blackwell GEMM 基准曲线解读（为什么小 $K$ 略逊于 cuBLAS，大 $K$ 逼近 99.3%？）

回顾教程中在 Blackwell（$M = N = 8192$）上测得的对比数据：
- **$K = 512$（仅 $512 / 64 = 8$ 步内层 $K$ 循环）**：`1004.18` vs. `1191.77 TFLOPS`（84.3%）。原因在于内层循环步数极短，**流水线填充/排空开销（Prologue/Drain）以及 Epilogue 时间占比显著放大**；同时 4 级缓冲区的预填充深度已达总步数的一半，这也是教程指出“对于极小的 $K$，采用 Stealing B 策略可能仍更优”的原因。
- **$K = 2048 \sim 8192$（32–128 步 $K$ 循环）**：稳态吞吐充分展开，Epilogue 被双缓冲 TMEM 彻底隐藏，性能攀升至 **1317.58 TFLOPS**（$K=4096$），在 $K=8192$ 处达到 cuBLAS 的 **99.3%**（1291.56 vs. 1301.11 TFLOPS）。
- **超越 cuBLAS 的最后一块拼图**：当前内核每个 CTA 仍独立从 HBM 加载完整的 $A$ 与 $B$，尚未利用 Blackwell **Multi-CTA（Cluster 2-CTA `tcgen05` 协作与 TMA Multicast）**将 $A/B$ 加载带宽减半并将 MMA 粒度翻倍——这将在教程 `14-multicta.py` 中进一步攻克。

---

## 5. 工程避坑指南：Warp 特化五大高频 Bug 与诊断

<div class="callout" markdown="1">
**Warp 特化调试第一铁律：先查“相位与循环次数对称性”，再查“Proxy 栅栏”，最后调 `maxnreg`！**

传统内核写错最多算错数值，而 Warp 特化内核只要任意一处 `mbarrier` 相位、谓词或循环次数不匹配，GPU 就会直接进入**永久挂起（Illegal Hang / Deadlock）**，直到触发 CUDA Timeout。
</div>

| 经典陷阱 | 典型现象 | 根因定位与修复方案 |
| :--- | :--- | :--- |
| **1. `empty_bar` 未对相位取反** | 内核启动瞬间 100% 死锁 | Producer 写成了 `mbarrier.wait(empty_bar, phase)`（第 0 轮等 Phase 0），而 `empty_bar` 初始正在 Phase 0 等 Consumer 到达，Consumer 却在等 Producer，形成经典闭环死锁。**必须传 `phase ^ 1` 或 `Counter.create(1, N)`** |
| **2. 忘记 `fence_async_shared()`** | 偶尔出现随机数值错误（多缓冲或高负载下复现） | 误以为 `mbarrier.arrive`/`wait` 自动涵盖 Async Proxy 可见性。**通用写 $\to$ TMA 写**与**通用读 $\to$ TMA 读**之间均必须插入 `fence_async_shared()` |
| **3. 各分区循环次数不一致** | 特定矩阵边界尺寸下死锁 | 例如 Load 分区遍历了全部 Tile，而 MMA/Epilogue 分区因提前 `break` 或调度器参数不一致少跑了一轮，导致生产者卡死在 `empty_bar` 或消费者卡死在 `ready_bar` |
| **4. 漏设 `maxnreg` 参数** | 非持久化内核性能不升反降 | Gluon Warp 特化默认 `maxnreg=256`，导致 $256 \times (\text{num\_warps}+4) \times 32 = 65{,}536$ 直接吃满整颗 SM，Occupancy 被迫跌至 1。非持久化带宽受限内核必须显式调低 `maxnreg`（如 `128`） |
| **5. Subtile Epilogue 未缩小 `c_desc` 块形状** | 非法显存访问或输出矩阵大面积错位 | `acc_smem` 已缩减为 `[BLOCK_M, BLOCK_N // SUBTILE_FACTOR]`，若宿主机 `TensorDescriptor.from_tensor(C, ...)` 仍保留 `[BLOCK_M, BLOCK_N]`，TMA 会按 4 倍大小越界读取 SMEM 并覆写邻近输出列 |

---

## 6. 深度推导与自测思考题

{% details 思考题 1：动态寄存器重分配（setmaxnreg）与 Occupancy 精确核算 %}
**题目**：假设在 Hopper/Blackwell GPU（每 SM 共 65,536 个 32-bit 寄存器，单线程硬件上限 255，寄存器分配对齐粒度为 8）上编写一个 Gluon Warp 特化内核：
- 默认分区 `num_warps = 4`；
- 工作分区配置为 `worker_num_warps = [1, 1, 2]`，`worker_num_regs = [24, 24, 40]`。

请计算：
1. 整个 CTA 物理占用的总 Warp 数 $W_{\text{total}}$ 是多少？
2. 若希望单颗 SM 至少能够并发驻留 **2 个 CTA（Occupancy = 2）**，宿主机启动时可设置的**最大合法 `maxnreg`**（按 8 对齐）是多少？
3. 在第 2 问的 `maxnreg` 配置下，若编译器将三个工作分区打包进同一个 Warpgroup 并统一按其最高需求 `40 regs/thread` 执行 `setmaxnreg.dec`，默认分区的 4 个 Warp 最多能通过 `setmaxnreg.inc` 获得多少个寄存器/线程？

**精讲解答**：
1. **总 Warp 数计算**：
   工作分区声明的 Warp 总数为 $1 + 1 + 2 = 4$ 个，刚好凑满 **1 个完整的 Warpgroup**（无需额外填充 Warp）：
   $$W_{\text{workers\_padded}} = 4 \cdot \left\lceil \frac{4}{4} \right\rceil = 4, \qquad W_{\text{total}} = \text{num\_warps} + 4 = 8\ \text{warps}\ (256\ \text{threads})$$
2. **满足 Occupancy = 2 的最大 `maxnreg`**：
   单个 CTA 预留的物理寄存器数不得超过 SM 总寄存器池的一半（$65{,}536 / 2 = 32{,}768$）：
   $$\text{maxnreg} \times W_{\text{total}} \times 32 \le 32{,}768 \implies \text{maxnreg} \le \frac{32{,}768}{256} = \mathbf{128}$$
   因此最大可设置 `maxnreg = 128`（注意：若工作分区总 Warp 数为 5，则向上取整为 8 个 Warp，$W_{\text{total}} = 12$，最大 `maxnreg` 会骤降至 $\lfloor 32768 / 384 \rfloor_{\text{align 8}} = 80$！这就是为什么设计工作分区时应尽量让其总 Warp 数不超过 4 的倍数）。
3. **默认分区实际可得寄存器数**：
   Worker Warpgroup（128 线程）通过 `setmaxnreg.dec 40` 后实际占用寄存器数为：
   $$R_{\text{worker}} = 128 \times 40 = 5{,}120$$
   单 CTA 池中剩余给 Default Warpgroup（4 Warps = 128 线程）的寄存器总数为：
   $$R_{\text{default}} = 32{,}768 - 5{,}120 = 27{,}648$$
   分摊到每个默认分区线程：
   $$R_{\text{default/thread}} = \frac{27{,}648}{128} = \mathbf{216\ \text{regs/thread}}$$
   216 既是 8 的整数倍又 $\le 255$，因此默认分区可直接通过 `setmaxnreg.inc.sync.aligned.u32 216` 获得 **216 regs/thread**，比静态均匀分配的 128 regs/thread 高出整整 **68.75%**。
{% enddetails %}

{% details 思考题 2：store_partition 流水线深度与谓词 pred=i >= outstanding_stores 的严密证明 %}
**题目**：回顾逐元素加法 `store_partition` 的核心同步代码：
```python
outstanding_stores: gl.constexpr = num_buffers - 1
for i in range(gl.cdiv(ynumel, YBLOCK)):
    ...
    mbarrier.wait(c_ready_bar, phase)
    tma.async_store(c_desc, [xoff, yoff], c_buf)
    tma.store_wait(outstanding_stores, deps=[c_bufs])
    c_empty_bar = c_empty_bars.index((i - outstanding_stores) % num_buffers)
    mbarrier.arrive(c_empty_bar, count=1, pred=i >= outstanding_stores)
```
请回答以下两个问题：
1. 为什么 `outstanding_stores` 最大只能设为 `num_buffers - 1`，而**不能**设为 `num_buffers`？
2. 设 `num_buffers = 2`（故 `outstanding_stores = 1`）。如果在第 184 行**误删了谓词 `pred=i >= outstanding_stores`**（即无条件执行 `mbarrier.arrive`），请逐拍追踪 $i = 0, 1, 2$ 时 `c_empty_bars[0]` 和 `c_empty_bars[1]` 的相位变化，指出程序会在哪一步发生什么灾难性错误！

**精讲解答**：
1. **为何不能设 `outstanding_stores = num_buffers`**：
   假设 `num_buffers = 2` 且 `outstanding_stores = 2`。当 $i = 0, 1$ 发射两次 `tma.async_store` 后，两块缓冲区 `c_buf[0]` 和 `c_buf[1]` 均处于在途未确认状态，但 `tma.store_wait(2)` 允许 2 个在途请求同时存在而直接放行，且如果按 `i >= 2` 才触发 `c_empty_bar.arrive`，则 `compute_partition` 在生产第 $i = 2$ 块时永远等不到 `c_empty_bar[0]` 释放——形成**彻底死锁**！反之，若在 $i = 1$ 就贸然释放 `c_empty_bar[0]`，此时 `tma.store_wait(2)` 并未保证第 0 次 TMA Store 已读完 `c_buf[0]`，导致 `compute_partition` 覆写正在被 TMA 读取的内存（**静默数据损坏**）。因此，对于深度为 $N$ 的环形输出队列，最多只能保持 $N - 1$ 个未确认的在途存储，留出至少 1 个刚确认读完的槽位释放给生产者。
2. **误删 `pred=i >= 1` 时的逐拍崩溃追踪（`num_buffers = 2`, `outstanding_stores = 1`）**：
   - 初始状态：`c_empty_bars[0]` 和 `c_empty_bars[1]` 的硬件相位均为 $P_{\text{hw}} = 0$。
   - **当 `store_partition` 执行 $i = 0$ 时**：
     - 发起 `tma.async_store(c_buf[0])`，执行 `tma.store_wait(1)`（当前仅有 1 个在途，立即返回）；
     - 计算索引 `(0 - 1) % 2 = 1`，即指向 **`c_empty_bars[1]`**！
     - 若没有 `pred=i >= 1`，此时会**错误地对 `c_empty_bars[1]` 提前执行 1 次 `arrive`**，导致 `c_empty_bars[1]` 的硬件相位从 $0 \to \mathbf{1}$！
   - **此时看 `compute_partition` 的行为**：
     - $i = 1$（`store_idx=1, store_phase=0`）：`wait(c_empty_bars[1], 1)`。糟了！刚才 `store_partition` 已经把 `c_empty_bars[1]` 翻转到了 $P_{\text{hw}} = 1$（Phase 1 正在进行中），因此 `compute_partition` 原本应该立即通过的首次等待，现在因为 $P_{\text{hw}} == 1$ **竟然被直接阻塞了！**
     - 而 `store_partition` 接下来在 $i = 1$ 会阻塞在 `wait(c_ready_bars[1], 0)` 上，等待 `compute_partition` 生产第 1 块数据！
     - **结果**：二者在第 $i = 1$ 步瞬间陷入**永久双向死锁**！这充分说明了 `pred=i >= outstanding_stores` 是维持双屏障相位严格同步的必要条件。
{% enddetails %}

{% details 思考题 3：Blackwell SMEM / TMEM 约束下的多级缓冲与子分块联合容量设计 %}
**题目**：在 Blackwell（每 SM 共享内存上限 228 KB，张量内存 TMEM 上限 256 KB）上，考虑将本教程的持久化 Warp 特化 GEMM 从 FP16 扩展到以下两种配置变体，请分别核算 SMEM 与 TMEM 占用，判断配置是否合法并给出可行调整方案：
- **变体 A**：保持 FP16 输入输出与 `BLOCK_M=128, BLOCK_N=256, BLOCK_K=64`，希望把 `SUBTILE_FACTOR` 从 `4` 降为 `2`（减少一半 Epilogue 循环次数与 TMA Store 发射次数），同时保持 `num_buffers = 4` 与双缓冲 TMEM。
- **变体 B**：改为 **FP8（1 字节）输入、FP16（2 字节）输出、FP32（4 字节）累加**，并将 `BLOCK_K` 加倍至 `128`（保持 `BLOCK_M=128, BLOCK_N=256`），同时期望将操作数环形缓冲区提升到 `num_buffers = 5` 且保持 `SUBTILE_FACTOR = 4`。

**精讲解答**：
- **变体 A 核算**：
  - **TMEM**：双缓冲 FP32 累加器仍为 $2 \times 128 \times 256 \times 4\text{ B} = 256\text{ KB} \le 256\text{ KB}$（合法）。
  - **SMEM**：
    - 操作数环形缓冲（4 级）：$4 \times (128 \times 64 + 64 \times 256) \times 2\text{ B} = 4 \times 48\text{ KB} = 192\text{ KB}$；
    - 子分块 Epilogue 缓冲（`SUBTILE_FACTOR = 2`，形状 `[128, 128]` FP16）：$128 \times 128 \times 2\text{ B} = 32\text{ KB}$；
    - 总计：$192 + 32 = \mathbf{224\text{ KB}} \le 228\text{ KB}$！
  - **工程判断**：算上少量 `mbarrier`（仅数百字节）与编译器对齐开销，224 KB 处于 228 KB 的极限红线边缘（仅剩 4 KB 余量），**在物理上刚好勉强合法**；但若存在其他持久化元数据或需要更宽裕的 `acc_smem` 双缓冲，建议维持 `SUBTILE_FACTOR = 4`（208 KB）或将 `num_buffers` 降为 3（$144 + 32 = 176\text{ KB}$）。
- **变体 B 核算**：
  - **单级操作数大小（FP8 = 1 B，`BLOCK_K = 128`）**：
    - $A$ 块：$128 \times 128 \times 1\text{ B} = 16\text{ KB}$；
    - $B$ 块：$128 \times 256 \times 1\text{ B} = 32\text{ KB}$；
    - 单级操作数仍为 $16 + 32 = \mathbf{48\text{ KB}}$（FP8 字节减半正好抵消 `BLOCK_K` 加倍！）。
  - **5 级环形缓冲 SMEM 总额**：
    - 操作数缓冲：$5 \times 48\text{ KB} = \mathbf{240\text{ KB}} > 228\text{ KB}$！
    - 加上 `SUBTILE_FACTOR = 4` 的 FP16 `acc_smem`（$16\text{ KB}$），总计高达 **$256\text{ KB} > 228\text{ KB}$**，**严重超限，无法编译运行**！
  - **可行调整方案**：
    1. 保持 `num_buffers = 4`（总 SMEM 回到 $192 + 16 = 208\text{ KB} \le 228\text{ KB}$），此时由于单步 `BLOCK_K = 128` 使单次 `tcgen05_mma` 计算量翻倍，4 级缓冲的算术掩盖窗口本身已扩大至 FP16 的 2 倍，完全足够隐藏 HBM 延迟；
    2. 或结合 Blackwell **2-CTA Cluster 协作（Tutorial 14）**：两个 CTA 各加载一半 $B$ 矩阵（每个 CTA 的 $B$ 块从 32 KB 减半至 16 KB，单级操作数降至 $16 + 16 = 32\text{ KB}$），此时即便上到 **`num_buffers = 6`** 也仅需 $6 \times 32 + 16 = 208\text{ KB} \le 228\text{ KB}$！
{% enddetails %}
