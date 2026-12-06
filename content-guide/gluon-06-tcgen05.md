在 Gluon 硬件原生编程体系中，本讲是跨越 **Hopper（SM90）** 与 **Blackwell（SM100）** 两代 GPU 计算微架构的关键分水岭。上一讲（`05-wgmma`）利用 Hopper 的第四代 Tensor Core（`wgmma.mma_async`）将矩阵乘计算推向极致，但同时也暴露出 Hopper 架构最核心的物理瓶颈——**累加器驻留寄存器堆引发的寄存器压力墙（Register-Pressure Wall）**。Blackwell 通过引入 **256 KB/SM 的专用张量内存（TMEM）**、**单线程发射的异步 `tcgen05.mma` 指令**以及**基于 `mbarrier` 的显式完成追踪（`tcgen05.commit`）**，从微架构底层重构了 GEMM 数据通路。

---

## 学习地图与核心系统瓶颈：Hopper WGMMA vs Blackwell `tcgen05`

### 为什么 Hopper WGMMA 会撞上“寄存器压力墙”？

单个 NVIDIA SM 的寄存器堆（Register File，RF）容量长期固定在 **64K × 32-bit = 256 KB**，且单条线程的硬件寄存器上限为 **255 个 32-bit 寄存器**。在 Hopper SM90 的 `wgmma.mma_async` 架构下，FP32 累加器必须全程常驻在执行该指令的 Warp Group（4 个 Warp = 128 条线程）的寄存器堆中：

- 若单个 Warp Group 承担一个 `128 × 256` 的 FP32 累加器分块，则累加器本身就需要：
  $$\text{Regs}_{\text{acc}} = 128 \times 256 = 32{,}768 \text{ 个 32-bit 寄存器} = 128\text{ KB}$$
  平摊到 128 条线程上，**仅累加器就独占 $32{,}768 / 128 = 256$ 个寄存器/线程**——这已经直接突破单线程 255 寄存器的硬件上限，尚未计入地址偏移、TMA 描述符、循环变量与 Epilogue 转换所需的临时寄存器！
- 即便退而求其次采用 `128 × 128` 累加器（128 regs/thread），一旦尝试在单 CTA 内**双缓冲累加器**以重叠主循环与 Epilogue（或同时沿 $M$ 维计算两个 `128 × 128` 分块 `ub` + `vb`），寄存器需求立刻翻倍至 256 regs/thread，迫使内核要么触发灾难性的 Local Memory Spill（寄存器溢出至显存/L1），要么动用 2 个以上 Warp Group 并依赖 `setmaxnreg` 动态重分配寄存器，严重压缩片上并发度。

### Blackwell 的架构级解法：256 KB 专用 TMEM

Blackwell（SM100）在每个 SM 内新增了一块物理独立、与第五代 Tensor Core（`tcgen05`）紧耦合的二维片上存储空间——**Tensor Memory（TMEM）**：

$$\text{TMEM 容量/SM} = 128\text{ 行（Lanes）} \times 512\text{ 列（Columns）} \times 32\text{-bit} = 65{,}536 \times 4\text{ B} = 256\text{ KB}$$

这一设计彻底将 **累加器存储** 与 **通用线程寄存器堆（256 KB RF）** 解耦：

- 单个 `128 × 128` FP32 累加器仅占用 TMEM 中的 **128 列（64 KB）**，寄存器占用为 **0**；
- 在双分块流水线内核（`blocked_matmul_pipelined_kernel`）中同时驻留两个 `128 × 128` FP32 累加器（`ub_tmem` 与 `vb_tmem`），总共也仅占用 **256 列（128 KB）**——刚好占单个 SM 全部 TMEM 的 50%，使单个 SM 仍可同时并发驻留 **2 个 CTA**，同时 256 KB 通用寄存器堆完全解放给地址计算、流水控制与高吞吐 Epilogue。

### Hopper WGMMA 与 Blackwell `tcgen05` 架构逐项对比

| 架构维度 | Hopper `wgmma.mma_async`（SM90） | Blackwell `tcgen05.mma`（SM100） |
| :--- | :--- | :--- |
| **累加器（D/C）存储位置** | **通用寄存器堆（RF）**，易触发 255 regs/thread 寄存器墙 | **专用张量内存（TMEM，256 KB/SM）**，完全释放 RF 压力 |
| **指令发射模型** | **Warp Group 协同发射**（全部 128 线程锁步执行） | **单线程异步发射**（仅需 1 条 Elected 线程发射，其余线程可执行其他工作） |
| **操作数 A（LHS）位置** | SMEM 或 RF | **SMEM 或 TMEM**（FP16/FP8 位于 TMEM 时以 `col_stride=1` 打包） |
| **操作数 B（RHS）位置** | SMEM（`NVMMASharedLayout`） | **SMEM**（`NVMMASharedLayout`，支持零拷贝 `.permute((1, 0))` 转置视图） |
| **完成同步机制** | 隐式指令计数记分板（`wgmma.commit_group` + `wgmma.wait_group N`） | **显式 `mbarrier` 到达信号**（`tcgen05_commit(bar)` 或内联 `mbarriers=[bar]`） |
| **累加器清零机制** | 软件清零 RF 或 `scale-d = 0` | 硬件原语标志 **`use_acc=False`**，零周期跳过 TMEM 读前清零 |
| **资源分配与占用率影响** | 静态寄存器/SMEM 决定 CTA 占用率 | TMEM **动态按列分配**（$[32, 512]$ 2 的幂次）；不足时**硬件阻塞等待** |

<div class="callout" markdown="1">
<strong>核心架构直觉</strong>：Blackwell 将 SM 片上存储从“256 KB RF + 228 KB SMEM”升级为三足鼎立的“<strong>256 KB RF + 228 KB SMEM + 256 KB TMEM</strong>”。RF 回归标量/向量 ALU 与控制流，SMEM 专注 TMA 异步缓冲与操作数 B 供给，TMEM 专职承载高带宽 Tensor Core 累加器与片上中间结果。
</div>

---

## Blackwell SM 硬件数据通路与单线程异步发射模型

### Blackwell SM 全链路硬件数据通路（ASCII 微架构图）

下面的微架构图完整刻画了 `blocked_matmul_kernel` 与 `blocked_matmul_pipelined_kernel` 中数据从 HBM3e 显存经由 TMA、SMEM、`tcgen05`、TMEM、RF 再到 Epilogue 写回的物理路径，以及独立于数据通路的异步代理（Async Proxy）与 `mbarrier` 控制面：

```text
+======================================================================================+
|                           Blackwell SM (SM100) Hardware Datapath                     |
+======================================================================================+
|                                                                                      |
|  [HBM3e Global Memory]                                                               |
|     |  (TensorDescriptor: A[M,K], B[K,N])                                            |
|     v  tma.async_load()  -------------[tx-bytes arrival]-----------+                 |
|  +-----------------------+                                         v                 |
|  |  TMA Engine (Async)   |                               +-------------------+       |
|  +-----------------------+                               |  mbarrier (SMEM)  |       |
|     |  NVMMASharedLayout (Swizzled)                      |  - load_ub_bars   |       |
|     v                                                    |  - load_v_bars    |       |
|  +------------------------------------------------+      |  - mma_ub_bars    |       |
|  |  Shared Memory (SMEM, up to 228 KB/SM)         |      |  - mma_vb_bars    |       |
|  |  [a_smem / u_bufs / v_bufs]  [b_smem / b_bufs] |      +-------------------+       |
|  +------------------------------------------------+          ^           |           |
|     | (Async Proxy Read; if written by threads,              |           |           |
|     |  requires fence_async_shared() BEFORE mma)             |           |           |
|     v                                                        |           | mbarrier  |
|  +------------------------------------------------+          |           | .wait()   |
|  |  5th-Gen Tensor Core (tcgen05)                 |          |           |           |
|  |  - Single-Thread Async Dispatch (elect.sync)   |--tcgen05_commit()----+           |
|  |  - Implicit Hardware FIFO Pipelining Queue     |                                  |
|  +------------------------------------------------+                                  |
|     |  In-place Accumulate (use_acc=False -> zero-init; use_acc=True -> +=)          |
|     v                                                                                |
|  +----------------------------------------------------------------------+            |
|  |  Tensor Memory (TMEM, 256 KB/SM = 128 Lanes x 512 Cols x 32-bit)     |            |
|  |  Rows   0..31  <===> Warp 0 (32 lanes, 1 row/lane via 32x32b atom)   |            |
|  |  Rows  32..63  <===> Warp 1 (32 lanes, 1 row/lane via 32x32b atom)   |            |
|  |  Rows  64..95  <===> Warp 2 (32 lanes, 1 row/lane via 32x32b atom)   |            |
|  |  Rows  96..127 <===> Warp 3 (32 lanes, 1 row/lane via 32x32b atom)   |            |
|  +----------------------------------------------------------------------+            |
|     |  tmem.load()  (PTX: tcgen05.ld.sync.aligned.32x32b.*)                          |
|     v                                                                                |
|  +------------------------------------------------+                                  |
|  |  Register File (RF, 256 KB/SM)                 |                                  |
|  |  Epilogue: FP32 acc -> acc.to(fp16) downcast   |                                  |
|  +------------------------------------------------+                                  |
|     |  c_smem.store(acc.to(dtype))  (Generic Proxy Write)                            |
|     v                                                                                |
|  +------------------------------------------------+                                  |
|  |  fence_async_shared()  [Generic -> Async Proxy]|                                  |
|  +------------------------------------------------+                                  |
|     |  tma.async_store(c_desc, ..., c_smem) -> tma.store_wait(pendings=0)            |
|     v                                                                                |
|  [HBM3e Global Memory: C[M,N]]                                                       |
+======================================================================================+
```

### 单线程异步发射、`tcgen05_commit` 与隐式硬件保序

理解 `tcgen05` 的执行语义必须抓住三个相互耦合的底层硬件机制：

1. **单线程异步发射（Single-Thread Async Dispatch）**：
   - 在 PTX 层面，`tcgen05.mma` 与 `tcgen05.commit` 不再像 `wgmma` 那样需要 128 条线程同时执行，而是由编译器选出的一条单线程（通过 `elect.sync`）向 Tensor Core 硬件队列异步提交描述符。
   - 在 Gluon 中，`tcgen05_mma(...)` 与 `tcgen05_commit(bar)` 呈现为简洁的 Block 级语义，底层由编译器自动降级为单线程发射。这一特性直接为后续教程的 **Warp 特化（Warp Specialization）** 铺平了道路——只需分配 1 个 Warp 专门负责发射 `tcgen05.mma`，无需冻结整个 4-Warp 的 Warp Group！
2. **显式 `mbarrier` 完成追踪**：
   - `tcgen05_commit(bar)` 的语义是**带屏障语义的队列尾标记（FIFO Fence Marker）**：它在硬件队列中紧随之前所有已发射的 `tcgen05_mma` 之后入队；当且仅当**此前所有 `tcgen05_mma` 全部完成（含 SMEM 读取完成与 TMEM 累加写回完成）**时，Tensor Core 硬件才会对 `bar` 执行一次 `arrive` 操作，翻转目标奇偶相位。
   - 也可以通过 `tcgen05_mma(..., mbarriers=[bar], mbarrier_preds=[pred])` 将 commit 内联到最后一条 MMA 中，并在循环边界通过布尔谓词 `pred` 实现条件提交。
3. **三条隐式硬件保序规则（Implicit Hardware Pipelining）**：
   硬件保证以下指令对按发射序严格流水化执行，**无需软件插入额外屏障**：
   - 两条及以上**同形状、同累加器类型**的 `tcgen05_mma`（连续写入同一 `acc_tmem` 时，硬件自动保障 RAW/WAW 累加相关性）；
   - `tcgen05_mma` $\rightarrow$ `tcgen05_commit`（commit 绝不会早于先前的 MMA 完成）；
   - `tcgen05_cp` $\leftrightarrow$ `tcgen05_mma`（SMEM→TMEM 异步拷贝与 MMA 自动串行化）。

   正因如此，在 `blocked_matmul_pipelined_kernel` 的尾部排空阶段（第 572–587 行），倒数第二轮的 `UB(N-1)` 和 `VB(N-1)` **无需调用 `tcgen05_commit`**，只需在最后一轮 `UBN` 和 `VBN` 之后分别 commit `ub_bar` 与 `vb_bar` 即可保证全部累积结果写回完毕。

<div class="callout" markdown="1">
<strong>异步代理（Async Proxy）与 <code>mbarrier</code> 隔离两条铁律</strong>：
<ol>
<li><strong>单向 Fence 规则</strong>：通用线程写 SMEM（如 <code>b_smem.store</code> 或 Epilogue 中的 <code>c_smem.store</code>）走 Generic Proxy，而 <code>tcgen05_mma</code> 与 <code>tma.async_store</code> 走 Async Proxy，因此<strong>写入 SMEM 之后、发射异步指令之前必须调用 <code>fence_async_shared()</code></strong>。相反，<code>mbarrier.wait</code> 返回即意味着 <code>tcgen05_mma</code> 已完成对 SMEM 的全部读取，随后复用 SMEM 缓冲（如再次发起 TMA load）<strong>不需要</strong>额外 fence。</li>
<li><strong>禁止混用未重置的 <code>mbarrier</code></strong>：TMA 的完成通过字节计数（<code>mbarrier.expect(bar, nbytes)</code> + 硬件 <code>complete_tx</code>）驱动，而 <code>tcgen05_commit</code> 通过到达计数驱动。将同一 <code>mbarrier</code> 不经 <code>mbarrier.invalidate(bar)</code> + <code>mbarrier.init(bar, count=1)</code> 就跨 TMA 与 <code>tcgen05_mma</code> 复用会产生<strong>未定义行为（UB）</strong>。</li>
</ol>
</div>

---

## TMEM 物理拓扑、`TensorMemoryLayout` 与 Warp 行归属权解剖

### 物理拓扑：128 Lanes × 512 Columns 与 32 Lanes/Warp 归属权

TMEM 并非像 SMEM 那样支持任意线程随机访问任意地址。硬件将 TMEM 的 128 行（又称 Datapath Lanes）硬连线切分为 4 个不相交的 32 行分区，严格绑定至 Warp Group 内的 4 个 Warp：

$$\text{Row}(\text{warp\_id}, \text{lane\_id}) = (\text{warp\_id} \bmod 4) \times 32 + \text{lane\_id}, \quad \text{lane\_id} \in [0, 31]$$

```text
                Columns (0 .. 511, each cell = 32-bit, allocated in powers of 2 in [32, 512])
              +-------------------------------------------------------------------------------+
Rows   0..31  |  Warp 0 (and Warp 4 if num_warps=8)  |  lane t owns Row (0  + t)              |
              +-------------------------------------------------------------------------------+
Rows  32..63  |  Warp 1 (and Warp 5 if num_warps=8)  |  lane t owns Row (32 + t)              |
              +-------------------------------------------------------------------------------+
Rows  64..95  |  Warp 2 (and Warp 6 if num_warps=8)  |  lane t owns Row (64 + t)              |
              +-------------------------------------------------------------------------------+
Rows  96..127 |  Warp 3 (and Warp 7 if num_warps=8)  |  lane t owns Row (96 + t)              |
              +-------------------------------------------------------------------------------+
```

由该硬件拓扑直接推导出 `06-tcgen05.py` 中列出的全部编程约束：

1. **为什么需要 4 个或 8 个 Warp？** 单个 Warp 只能覆盖 32 行，要完整访问 128 行的 TMEM 张量至少需要 **4 个 Warp（1 个 Warp Group）**；当 `num_warps = 8` 时，Warp 0–3 与 Warp 4–7 分别映射到相同的行分区，但沿**列方向（Columns）**并行分担读写（例如在 Epilogue 中由 2 个 Warp Group 并发执行 `tcgen05.ld` 与 FP32→FP16 转换，使尾声吞吐翻倍）。
2. **`32x32b` 访存原子与 `tmem.get_reg_layout()`**：在 `32x32b` 原子下，每条线程（lane）负责加载/存储自己所绑定的那 1 行上的若干 32-bit 列单元。因此，写入 TMEM 或从 TMEM 读出的寄存器张量必须严格满足该线程-行映射关系；在 Gluon 中直接通过 `tmem.get_reg_layout()` 查询合法寄存器布局，并用 `gl.convert_layout` 完成寄存器重排（经 SMEM 或 Warp Shuffle）。

### `TensorMemoryLayout` 块形状解剖：`[128, N]` vs `[64, N]` 与 `col_stride` 打包

对于逻辑形状为 $[M, N]$、元素位宽为 $b$ bit 的 2D 张量，配置 `TensorMemoryLayout(block=(blockM, blockN), col_stride=s)` 时，TMEM 中的物理排列取决于两个关键参数：

#### 1. 列步长 `col_stride`：打包（Packed）与非打包（Unpacked）

每个 TMEM 物理单元固定为 32-bit。当 $b < 32$（如 FP16 $b=16$ 或 FP8 $b=8$）时：

- **非打包模式（`col_stride = 32 // b`，对应注释中的 `unpacked=True`）**：每个逻辑元素独占 1 个 32-bit TMEM 单元（高位补空）。对于 FP32（$b=32$），`32 // 32 = 1`，即每个 FP32 元素占 1 列；对于 FP16（$b=16$），`col_stride = 2`，每元素仍占 1 列。
- **紧致打包模式（`col_stride = 1`，对应注释中的 `unpacked=False`）**：相邻 $32/b$ 个逻辑元素沿列维紧凑打包进同 1 个 32-bit 单元（例如 2 个 FP16 或 4 个 FP8 共占 1 列），此时要求 $\text{blockN} \ge 32 / b$。这正是 `small_mma_kernel` 中 `LHS_IN_TMEM=True` 的写法：
  - FP32 累加器：`acc_tmem_layout = TensorMemoryLayout(tmem_block, col_stride=32 // 32)` → 1 元素/列；
  - FP16 左操作数 $A$：`lhs_tmem_layout = TensorMemoryLayout(tmem_block, col_stride=1)` → 2 个 FP16 元素/列，节省 50% TMEM 列宽！

单个块占用的物理列数为：
$$\text{Cols}_{\text{block}} = \frac{\text{blockN} \cdot b \cdot \text{col\_stride}}{32}$$

#### 2. `blockM = 128` 与 `blockM = 64` 的多块排布差异

```text
Case A: block=(128, N)  [M=256, N=64 -> 2 blocks along M]
  Rows   0..127 : [ Block (m=0, n=0): cols 0..63 ] [ Block (m=1, n=0): cols 64..127 ]
  -> Total = 128 cols; each block cleanly occupies all 128 rows & a contiguous column slice!

Case B: block=(64, N)   [M=128, N=64 -> 2 blocks packed vertically to fill 128 rows]
  Rows   0..63  : [ Block 0: cols 0..63 ]
  Rows  64..127 : [ Block 1: cols 0..63 ]
  -> Total = 64 cols (saves columns, uses all 128 rows, BUT complicates slicing &
     FORBIDS multi-block tcgen05_mma!)
```

由此立即可知两条关键硬件规律：

1. **为何 `tcgen05_mma` 仅在单块时支持 `blockM = 64`？** 当 `blockM = 64` 且存在多个分块时，TMEM 会将偶数/奇数分块垂直折叠进上半 64 行（Rows `0..63`）和下半 64 行（Rows `64..127`）以填满 128 行；而 `tcgen05.mma` 的 `M=64` 指令形态硬件要求单块直寻址，不支持多块折叠后的切片寻址。因此在 `test_small_mma` 中，对于 `(M, N, K) = (256, 64, 64)`，代码显式取 `blockM = min(128, M) = 128`（切分为 2 个 `128 × 64` 块），而非 `blockM = 64`。
2. **为何 `blockN = 128` 往往是最优 MMA 指令形状？** 当 `blockM = 128, blockN = 128` 时，单条 `tcgen05.mma` 指令即可覆盖全部 128 行与高吞吐列宽，最大化 Tensor Core 阵列利用率，同时避免 `blockN = 256` 导致的单块 256 列过高 TMEM 占用或 SMEM 挤占。

---

## 交互式流水线实验与 3:2 载荷比软件流水线剖析

在深入代码细节之前，先使用下方交互式微架构流水线模拟器，直观对比不同分块配置与双缓冲深度下 TMA 加载、`tcgen05_mma` 计算与 `mbarrier` 等待气泡的时空重叠关系：

<div data-widget="triton-gluon-pipeline"></div>

### 从非流水线（1020 TFLOPS）到双分块流水线（1113 TFLOPS）的演进

#### 1. 算术强度跃升：为何沿 $M$ 维切分为 `U` 与 `V` 共享 `B`？

在 `blocked_matmul_kernel`（单分块 `128 × 128`）中，每步沿 $K$ 维推进 `BLOCK_K` 需要加载 1 块 $A$（$128 \times K_b$）和 1 块 $B$（$K_b \times 128$），执行 1 次 MMA，加载与 MMA 之比为 **2:1**。其计算访存比（Arithmetic Intensity，对 FP16 输入）为：

$$\text{AI}_{1\times 1} = \frac{2 \times 128 \times 128 \times K_b}{(128 K_b + 128 K_b) \times 2\text{ B}} = 64\text{ FLOP/Byte}$$

在 `blocked_matmul_pipelined_kernel` 中，每个 Program 负责沿 $M$ 维相邻的两个分块 $U$（`[off_m, k]`）和 $V$（`[off_m + BLOCK_M, k]`），**复用同一份共享内存中的 $B$ 分块**（`b_bufs`），每步加载 3 个分块（$U, B, V$）却驱动 2 次完整 MMA（$U \cdot B$ 与 $V \cdot B$），形成 **3:2 的载荷比**：

$$\text{AI}_{2\times 1} = \frac{2 \times (2 \times 128) \times 128 \times K_b}{(128 K_b + 128 K_b + 128 K_b) \times 2\text{ B}} = \frac{256}{3} \approx 85.33\text{ FLOP/Byte}$$

**HBM 流量直接降低 25%，算术强度精确提升 $4/3 = 1.333\times$！** 并且因为累加器存放在 TMEM 中，同时维护 `ub_tmem` 与 `vb_tmem` 不会增加任何寄存器压力。

#### 2. `get_and_increment` 双缓冲相位状态机解析

流水线内核中仅用一行辅助函数就精确管理了双缓冲槽位索引与 `mbarrier` 奇偶相位：

```python
@gluon.jit
def get_and_increment(counter):
    return counter % 2, counter // 2 & 1, counter + 1
```

对于深度为 2 的环形缓冲区（槽位 `0` 和 `1`），每次 `counter` 递增：

| `counter` | `index = counter % 2` | `phase = (counter // 2) & 1` | 物理含义 |
| :---: | :---: | :---: | :--- |
| `0` | `0` | `0` | 第 1 轮使用槽位 0，等待/触发相位 0 |
| `1` | `1` | `0` | 第 1 轮使用槽位 1，等待/触发相位 0 |
| `2` | `0` | `1` | 第 2 轮复用槽位 0，该槽位 `mbarrier` 已翻转至相位 1 |
| `3` | `1` | `1` | 第 2 轮复用槽位 1，该槽位 `mbarrier` 已翻转至相位 1 |
| `4` | `0` | `0` | 第 3 轮复用槽位 0，该槽位 `mbarrier` 翻回相位 0 |

每当同一个槽位再次被轮询到时，`counter` 恰好增加了 2，因此 `counter // 2` 恰好加 1，最低位 `& 1` 精确完成一次 `0 ↔ 1` 翻转！

#### 3. 为什么 `BLOCK_K = 64` + `num_warps = 8` 击败 `BLOCK_K = 128`？

对两个配置做精确的片上硬件资源核算（Blackwell SM100 上限：SMEM $\le 228\text{ KB}$，TMEM $= 512\text{ cols} = 256\text{ KB}$）：

| 配置（`BLOCK_M=128, BLOCK_N=128`） | 双缓冲 SMEM 占用（$U, V, B$） | TMEM 占用（`ub_tmem` + `vb_tmem`） | 理论最大占用率（CTAs/SM） | 实测吞吐（4 / 8 warps） |
| :--- | :--- | :--- | :---: | :---: |
| **`BLOCK_K = 128`** | $3 \times 2 \times 128 \times 128 \times 2\text{ B} = \mathbf{192\text{ KB}}$ | $2 \times 128\text{ cols} = \mathbf{256\text{ cols}}$ | **1 CTA/SM**（受 SMEM 卡死：$2 \times 192 > 228$） | `1040.27` / `1011.47 TFLOPS` |
| **`BLOCK_K = 64`** | $3 \times 2 \times 128 \times 64 \times 2\text{ B} = \mathbf{96\text{ KB}}$ | $2 \times 128\text{ cols} = \mathbf{256\text{ cols}}$ | **2 CTAs/SM**（$192\text{ KB} \le 228\text{ KB}$ 且 $512 \le 512\text{ cols}$） | `1000.51` / **`1113.49 TFLOPS`** |

同时注意尾声阶段的**交错重叠（Staggered Epilogue）**设计（第 590–604 行）：

```text
Time --->
  [Wait ub_bar] -> [ub_tmem.load() -> FP16 -> c_smem.store -> fence -> tma.async_store(U)]
                                                                            | (Async TMA Write!)
  [Wait vb_bar] ------------------------------------------> [vb_tmem.load() | ] -> [tma.store_wait] -> [c_smem.store(V) -> fence -> tma.async_store(V)]
```

在发出 `U` 块的 `tma.async_store` 之后，内核**并未立即调用 `tma.store_wait`**，而是先等待 `vb_bar` 并执行 `vb = vb_tmem.load()`，将 `vb` 从 TMEM 搬运到寄存器的延迟与 `U` 块向 HBM 写出的 TMA 延迟完全重叠；直到准备覆写同一个 `c_smem` 缓冲之前才调用 `tma.store_wait(pendings=0, deps=[c_smem])`！而当 `BLOCK_K = 64` 实现 2 CTAs/SM 且 `num_warps = 8` 时，2 个 Warp Group 并发分担 TMEM 加载、FP32→FP16 降精度与 SMEM 写入，显著缩短了双块 Epilogue 的非 Tensor Core 耗时，最终冲上 **1113.49 TFLOPS**。

<div class="callout" markdown="1">
<strong>通往下一讲的架构伏笔</strong>：在纯手动交错循环中，所有 Warp 仍需在 <code>mbarrier.wait</code> 上共同同步并串行经历“加载→发射 MMA→尾声”的阶段切换，导致 <code>BLOCK_K=128</code> 单 CTA 占用率下难以彻底隐藏所有气泡。在后续的 <strong>Warp 特化（Warp Specialization）</strong> 中，我们将把 TMA Producer Warp、单线程 MMA Consumer Warp 与 Epilogue Warp Group 彻底解耦为独立的异步协程流水线，在不依赖多 CTA 占用率的前提下也能榨干 Blackwell Tensor Core。
</div>

---

## 深度推导与工程自测练习

{% details 练习 1：Hopper 寄存器墙 vs Blackwell TMEM/SMEM 占用率定量推导 %}
**题目**：
1. 在非流水线内核 `blocked_matmul_kernel` 的基准测试中，`128 × 128 × 128` 取得了 `1019.46 TFLOPS`，但 `128 × 128 × 256` 却暴跌至 `563.13 TFLOPS`（几乎腰斩）。请从 SMEM 容量、TMEM 列分配与 SM 占用率（CTAs/SM）三个维度给出精确的定量计算解释。
2. 为什么在 `blocked_matmul_pipelined_kernel` 中，`BLOCK_M = BLOCK_N = 128, BLOCK_K = 64` 恰好能达到 2 CTAs/SM，而如果将两个累加器改为 `BLOCK_N = 256`（单累加器宽度翻倍），即便 `BLOCK_K = 32` 能否达到 2 CTAs/SM？为什么？

---

**参考解答**：

1. **`blocked_matmul_kernel` 中 `128×128×128` 与 `128×128×256` 对比**：
   - 每个 CTA 需在 SMEM 中分配 1 份 `a_smem`（FP16）、1 份 `b_smem`（FP16），尾声阶段还需 1 份 `c_smem`（$128 \times 128 \times 2\text{ B} = 32\text{ KB}$，可与主循环 SMEM 复用或叠加）。仅看主循环输入 SMEM：
     - `128 × 128 × 128`：$(128 \times 128 + 128 \times 128) \times 2\text{ B} = 64\text{ KB}$；TMEM 占用 `128` 列（64 KB）。单 SM（228 KB SMEM、512 列 TMEM）可同时驻留 **3 个 CTA**（$3 \times 64 = 192\text{ KB} \le 228\text{ KB}$ 且 $3 \times 128 = 384 \le 512$ 列）。由于非流水线内核内部存在 TMA 与 MMA 的串行等待气泡，**多 CTA 并发（3 CTAs/SM）通过 SM 级 CTA 切换隐藏了单个 CTA 内部的同步气泡**！
     - `128 × 128 × 256`：$(128 \times 256 + 256 \times 128) \times 2\text{ B} = 128\text{ KB}$。由于 $2 \times 128 = 256\text{ KB} > 228\text{ KB}$，单 SM 占用率骤降至 **1 CTA/SM**！在完全没有软件流水线的情况下，单个 CTA 每次 `mbarrier.wait(tma_bar)` 与 `mbarrier.wait(mma_bar)` 都会让整个 SM 陷入完全空转，导致算力从 `1019.46` 暴跌至 `563.13 TFLOPS`。

2. **`blocked_matmul_pipelined_kernel` 若将 `BLOCK_N` 增至 `256`**：
   - 每个 FP32 累加器（`128 × 256`）需占用 $256$ 列 TMEM。
   - 双累加器（`ub_tmem` + `vb_tmem`）合计占用 $2 \times 256 = 512$ 列 TMEM，**已占满单个 SM 的全部 512 列 TMEM**！
   - 即使 `BLOCK_K = 32` 使 SMEM 极小（仅 $3 \times 2 \times 128 \times 32 \times 2\text{ B} = 48\text{ KB}$），由于第 2 个 CTA 在执行 `allocate_tensor_memory` 时没有剩余 TMEM 列可用，会被硬件**动态阻塞**直至第 1 个 CTA 释放 TMEM，因此无法实现真正的 2 CTAs/SM 并发执行。
{% enddetails %}

{% details 练习 2：证明 `blocked_matmul_pipelined_kernel` 主循环中 `b_bufs` 无数据竞争 %}
**题目**：
观察 `blocked_matmul_pipelined_kernel` 第 539–565 行的主循环代码：
- 循环前 Prologue 执行了 2 次 `get_and_increment(load_counter)`（`load_counter` 变为 `2`），而 `mma_counter` 初始为 `0`。
- 主循环中先调用 `mma_index, mma_phase, mma_counter = get_and_increment(mma_counter)`，再调用 `load_index, load_phase, load_counter = get_and_increment(load_counter)`。

请证明：
1. 在主循环的任意第 $t$ 次迭代（$t = 0, 1, 2, \dots$）中，恒有 `load_index == mma_index` 且 `load_phase == mma_phase ^ 1`；
2. 为什么在等待 `mma_ub_bars[mma_index]` 后即可立即用 TMA 覆写 `u_bufs[load_index]`，但必须等到 `mma_vb_bars[mma_index]` 返回后才能覆写 `b_bufs[load_index]`？如果去掉第 554 行的 `mbarrier.wait(mma_ub_bars.index(mma_index), mma_phase)` 而只保留第 560 行的 `mbarrier.wait(mma_vb_bars.index(mma_index), mma_phase)`，覆写 `b_bufs` 是否依然安全？覆写 `u_bufs` 呢？

---

**参考解答**：

1. **双缓冲槽位与相位不变式证明**：
   - 在主循环第 $t$ 次迭代开始前，有 `mma_counter` $= t$，而因 Prologue 预先递增了 2 次，恒有 `load_counter` $= t + 2$。
   - 计算槽位索引：
     $$\texttt{load\_index} = (t + 2) \bmod 2 = t \bmod 2 = \texttt{mma\_index}$$
   - 计算奇偶相位：
     $$\texttt{load\_phase} = \left\lfloor \frac{t + 2}{2} \right\rfloor \mathbin{\&} 1 = \left(\left\lfloor \frac{t}{2} \right\rfloor + 1\right) \mathbin{\&} 1 = \texttt{mma\_phase} \oplus 1$$
   - 物理意义：当前正在被 `tcgen05_mma` 消费的槽位 `mma_index` 正是 2 步之后需要被下一次 TMA 加载（$U_{i+2}, B_{i+2}, V_{i+2}$）覆写的同一物理槽位 `load_index`；而这次 TMA 加载完成后将把 `load_ub_bars[load_index]` 推进到下一相位 `load_phase = mma_phase ^ 1`，正好匹配两轮之后 `mma_counter = t + 2` 时的等待相位！

2. **依赖链与竞争安全性证明**：
   - `u_bufs[slot]` 仅被 `UB_i`（即 `tcgen05_mma(u_bufs[slot], b_bufs[slot], ub_tmem)`）读取，因此只要 `mma_ub_bars[slot]` 完成即可安全覆写 `u_bufs[slot]`，实现 `U(i+2)` 加载与 `VB_i` 计算的重叠。
   - `b_bufs[slot]` 同时被 `UB_i` 和 `VB_i` 两条 MMA 读取。根据 `tcgen05` 的**隐式硬件保序规则**，`UB_i`（先发射）与 `VB_i`（后发射，且形状与累加器类型相同）按 FIFO 顺序执行，且 `tcgen05_commit(mma_vb_bars[slot])` 在 `VB_i` 之后入队，因此 `mma_vb_bars[slot]` 到达**严格蕴含 `UB_i` 与 `VB_i` 均已读取完毕 `b_bufs[slot]`**。
   - **思考延伸**：如果删掉第 554 行的 `wait(mma_ub_bars)`，则：
     - 第 557 行提前发起 `tma.async_load(..., u_bufs[slot])` 会与尚未完成的 `UB_i` 产生 **WAR（Write-After-Read）数据竞争**，导致结果错误！
     - 而把 `U(i+2)` 挪到 `wait(mma_vb_bars)` 之后虽然不会出错（因为 `mma_vb_bars` 隐含 `UB_i` 也已完成），但会损失将 `U(i+2)` 的 TMA 加载与 `VB_i` 的 MMA 计算重叠的流水收益。
{% enddetails %}

{% details 练习 3：`TensorMemoryLayout` 打包列宽计算与 `blockM = 64` 约束排查 %}
**题目**：
在 `small_mma_kernel` 的测试用例 `test_small_mma` 中，有一组参数为 `(M, N, K) = (256, 64, 64)`，输入 `A`、`B` 为 `float16`（$b = 16$），输出/累加器 `C`、`D` 为 `float32`（$b = 32$），且 `LHS_IN_TMEM = True`。
1. 请计算 `acc_tmem`（形状 `[256, 64]`，FP32）与 `lhs_tmem`（形状 `[256, 64]`，FP16，`col_stride = 1`）各自在 TMEM 中占用的原始列数，以及按硬件规则（$[32, 512]$ 区间内 2 的幂次向上取整）最终分配的 TMEM 列数与总字节数。
2. 为什么 `test_small_mma` 第 283 行写的是 `blockM = min(128, M)`（从而使 `M = 256` 时 `tmem_block = (128, 64)`），而不是统一设为 `blockM = 64`？如果强行传入 `tmem_block = (64, 64)` 会触发哪两条底层限制？

---

**参考解答**：

1. **TMEM 列数与容量精确核算**：
   - `tmem_block = (min(128, 256), 64) = (128, 64)`。由于 `blockM = 128`，沿 $M$ 维切分为 $256 / 128 = 2$ 个分块，沿 $N$（或 $K$）维为 $64 / 64 = 1$ 个分块。
   - **累加器 `acc_tmem`**（FP32，$b = 32$，`col_stride = 32 // 32 = 1`）：
     - 每个块占列数：$\text{blockN} \times 32 \times 1 / 32 = 64$ 列；
     - 2 个 $M$ 维分块并排排列在列方向：$2 \times 64 = 128$ 列（已是 2 的幂次，位于 $[32, 512]$）；
     - 物理字节数：$128\text{ 行} \times 128\text{ 列} \times 4\text{ B} = 64\text{ KB}$。
   - **打包左操作数 `lhs_tmem`**（FP16，$b = 16$，`col_stride = 1`）：
     - 每 2 个 FP16 元素打包进 1 个 32-bit TMEM 单元，因此每个 `(128, 64)` 块仅占 $64 \times 16 / 32 = 32$ 列；
     - 2 个 $M$ 维分块合计占用 $2 \times 32 = 64$ 列（已是 2 的幂次，位于 $[32, 512]$）；
     - 物理字节数：$128\text{ 行} \times 64\text{ 列} \times 4\text{ B} = 32\text{ KB}$（相比非打包布局 `col_stride = 2` 节省了一半列宽！）。
   - **该 CTA 总 TMEM 消耗**：$128 + 64 = 192$ 列（96 KB），远低于单 SM 512 列上限。

2. **为何禁止在 `M = 256` 时使用 `tmem_block = (64, 64)`**：
   - **限制一（多块垂直折叠与 `tcgen05_mma` 硬件约束）**：当 `M = 256` 且 `blockM = 64` 时，张量被划分为 $256 / 64 = 4$ 个分块。TMEM 会把多块 `blockM = 64` 垂直折叠进上下半区（Rows `0..63` 与 Rows `64..127`）以利用全部 128 行，但 **`tcgen05_mma` 仅支持单块（1 block）情形下的 `blockM = 64`**，多块时编译器/硬件不合法。
   - **限制二（指令吞吐效率）**：即便在合法的单块场景（如 `M = 64`），`blockM = 64` 仅激活半个 Warp Group（64 行）的 Tensor Core 阵列，性能显著弱于 `blockM = 128`（见基准测试中 `64×64×64` 仅 `671.77 TFLOPS` vs `128×128×128` 的 `1019.46 TFLOPS`）。因此工程实践中只要 $M \ge 128$，应始终选择 `blockM = 128`。
{% enddetails %}
