向量加法（$z_i = x_i + y_i$）在算法层面几乎没有复杂度，但在 GPU 系统工程中，它是建立 **Triton 块级 SPMD（Single Program, Multiple Data）编程心智模型** 的最小完备样本。本精学指南将从微架构视角拆解 `01-vector-add.py` 背后的编译器变换、访存合并（Memory Coalescing）、越界谓词掩码、异步启动网格与 Roofline 带宽瓶颈，为后续学习融合 Softmax、分块 GEMM、FlashAttention 乃至 Gluon 显式硬件控制奠定底层直觉。

---

## 一、本课在 Triton / Gluon 全栈中的定位

整个 Triton 与 Gluon 教程体系围绕一个核心主线演进：**如何在高并发 GPU 硬件层次（HBM $\rightarrow$ L2 Cache $\rightarrow$ Shared Memory / TMEM $\rightarrow$ Register File）上最大化有效带宽与张量核吞吐**。

- **Tutorial 01（本课）**确立 Triton 最核心的抽象边界：程序员只以**块（Block / Tile）**为粒度描述数据并行逻辑与显存访存；块内部如何划分给线程（Thread）、如何映射到 Warp、如何自动生成向量化访存指令（如 `LDG.E.128`），全部交由 Triton 编译器（MLIR TTIR $\rightarrow$ TTGIR $\rightarrow$ LLVM IR $\rightarrow$ PTX/AMDGCN）自动完成。
- **向上承接**：Tutorial 02（Fused Softmax）在此基础上引入片上 SRAM 数据驻留与算子融合；Tutorial 03（GEMM）引入二维分块与 L2 Swizzling；而 Module III–IV（Gluon）则会在需要压榨 Hopper/Blackwell 极限性能时，将本课由编译器隐藏的 **Layout、Warp 分配与异步流水线** 重新显式暴露给开发者。

---

## 二、硬件视角对比：Triton 块级 SPMD 与 CUDA 线程级 SIMT

传统 CUDA C++ 采用**标量线程级 SIMT** 编程：内核代码描述的是**单个线程（Single Thread）**的行为，开发者需要手动管理线程索引、步长、合并访存对齐、共享内存 Bank Conflict 与块内同步（`__syncthreads()`）。

Triton 则采用**块级 SPMD** 编程：每一个并行执行的内核实例称为一个 **Program**，在 GPU 硬件上直接对应一个 **CTA（Cooperative Thread Array，即 CUDA Thread Block）**。内核代码直接对长度为 `BLOCK_SIZE` 的一维或二维**块级张量（Block Tensor）**进行向量化运算。

### 等价 CUDA C++ 与 Triton 内核对照

下面展示与本课 `add_kernel` 语义等价的 CUDA C++ 实现（含单线程处理多元素以匹配 `BLOCK_SIZE=1024` / `num_warps=4` 的典型展开形态）：

```cpp
// CUDA C++ (SIMT 线程级视角：每个线程计算标量索引 idx)
__global__ void add_kernel_cuda(const float* __restrict__ x,
                                const float* __restrict__ y,
                                float* __restrict__ output,
                                int n_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        output[idx] = x[idx] + y[idx];
    }
}
```

而在 Triton 中，代码不再出现 `threadIdx.x`，而是直接以块为基本操作对象：

```python
pid = tl.program_id(axis=0)                     # CTA / Block 索引 (等价于 blockIdx.x)
block_start = pid * BLOCK_SIZE                  # 当前块在全局数组中的起始元素偏移
offsets = block_start + tl.arange(0, BLOCK_SIZE) # 长度 BLOCK_SIZE 的一维索引向量
mask = offsets < n_elements                     # 长度 BLOCK_SIZE 的布尔掩码向量
x = tl.load(x_ptr + offsets, mask=mask)         # 块级合并加载
y = tl.load(y_ptr + offsets, mask=mask)
tl.store(output_ptr + offsets, x + y, mask=mask) # 块级合并写回
```

### 核心架构维度对比表

| 架构维度 | CUDA C++（线程级 SIMT） | Triton（块级 SPMD） |
| :--- | :--- | :--- |
| **基本编程单元** | 单个标量线程（Thread），通过 `threadIdx` 区分 | 单个程序实例（Program / CTA），通过 `tl.program_id(axis)` 区分 |
| **数据表达形式** | 标量寄存器变量（`float a = x[idx]`） | 静态形状的块级张量（如 `tensor<1024xf32>`），分布存储在 CTA 内所有线程的寄存器堆中 |
| **合并访存（Coalescing）** | 需手工确保相邻 `threadIdx.x` 访问相邻地址，向量化需显式强转 `float4*` | 编译器分析 `tl.arange(0, BLOCK_SIZE)` 连续性，自动分配 `BlockedLayout` 并合成 `LDG.E.128`（128-bit 向量指令） |
| **Warp 并发度控制** | 通过 `blockDim.x` 显式指定每块线程数（如 128、256） | 通过启动参数 `num_warps`（默认 `4`，即 $4 \times 32 = 128$ 线程/CTA）控制，与算法分块 `BLOCK_SIZE` 解耦 |
| **越界保护机制** | 标量分支 `if (idx < n)`，可能引入控制流分支指令 | 向量化谓词掩码 `mask = offsets < n_elements`，直接降级为硬件谓词访存指令 `@p ld.global` |
| **共享内存与块内同步** | 显式声明 `__shared__` 并手工插入 `__syncthreads()` | 编译器按数据依赖与 Layout 转换需求自动分配 SRAM 并插入 `bar.sync` |

---

## 三、指针算术、`tl.arange` 与底层访存合并机制

初学者阅读 `add_kernel` 时最容易产生语法误解的两行代码是：

```python
offsets = block_start + tl.arange(0, BLOCK_SIZE)
x = tl.load(x_ptr + offsets, mask=mask)
```

### 1. `x_ptr + offsets` 的真实类型是“指针张量”

在 C/C++ 中，指针加整数得到单个新指针；而在 Triton 的类型系统（TTIR）中，`x_ptr` 是一个标量设备指针 `!tt.ptr<f32>`，`offsets` 是一个形状为 `[BLOCK_SIZE]` 的整数块张量 `tensor<1024xi32>`。二者执行广播加法 `x_ptr + offsets` 后，生成的不是单个指针，而是一个**包含 `BLOCK_SIZE` 个独立地址的指针张量**：

$$\text{ptrs} = \texttt{x\_ptr + offsets} \;\in\; \texttt{tensor<1024x!tt.ptr<f32>>}$$

其第 $k$ 个元素指向字节地址 $\text{addr}(x) + (\text{pid} \cdot \text{BLOCK\_SIZE} + k) \times \text{sizeof}(\text{dtype})$（Triton 遵循类似 C 语言的**按元素类型步长缩放的指针算术**，偏移量以元素个数而非字节数计）。

### 2. 为什么 `BLOCK_SIZE` 必须是 `tl.constexpr` 且为 2 的幂次？

1. **编译期静态形状约束**：Triton 在 JIT 编译阶段将 Python AST 降级为 MLIR 张量运算，所有块级张量的维度（如 `tl.arange(0, BLOCK_SIZE)` 的上界）必须在编译期已知，才能完成寄存器分配、Layout 推导与循环展开。标记 `BLOCK_SIZE: tl.constexpr` 会使 Triton 按不同的 `BLOCK_SIZE` 值特化编译出不同的机器码内核。
2. **2 的幂次（Power-of-Two）硬件映射**：`tl.arange(start, end)` 要求区间长度 `end - start` 必须为 $2^k$（例如 `64, 128, 256, 512, 1024`）。原因是 GPU 的 Warp 宽度（32，AMD 为 64）、向量化访存宽度（128-bit = 4 个 FP32）以及共享内存 Bank 数（32）全部是 2 的幂次。

### 3. `BLOCK_SIZE=1024` 在 `num_warps=4` 下的硬件合并访存推导

默认情况下，Triton 以 `num_warps=4` 编译该内核，即每个 CTA 启动 $4 \times 32 = 128$ 个硬件线程处理 $1024$ 个 FP32 元素：

- **单线程负责元素数**：$1024 / 128 = 8$ 个 FP32 元素（即 $32\text{ B}$）。
- **向量化事务生成**：编译器识别到 `offsets` 具有单位步长（stride $= 1$）且 `BLOCK_SIZE` 与 `128` 整除，且通常在满足对齐条件时将每个线程的连续 4 个 FP32 打包为一条 **128-bit 向量加载指令（`LDG.E.128` / `ld.global.v4.f32`）**，共发射 2 条向量加载指令即可读完 8 个元素。
- **Warp 级合并事务（Coalesced Memory Transactions）**：
  - 同一 Warp 的 32 个线程同时执行一条 `LDG.E.128` 时，单次共请求 $32 \times 16\text{ B} = 512\text{ B}$ 的**严格连续**内存区间；
  - 现代 NVIDIA GPU（Ampere/Hopper/Blackwell）的 L1/L2 Cache Line 大小为 $128\text{ B}$（由 4 个 $32\text{ B}$ Sector 组成）；
  - 这 $512\text{ B}$ 连续地址恰好命中 $4$ 条完整的 $128\text{ B}$ Cache Line（$16$ 个连续的 $32\text{ B}$ Sector），**有效字节利用率达到 $100\%$，零冗余缓存行浪费**。

---

## 四、越界掩码（`mask`）与尾块（Tail Block）精确追踪

当向量长度 `n_elements` 不是 `BLOCK_SIZE` 的整数倍时，最后一个 Program 的偏移范围会超出分配给张量的有效显存。我们用官方单元测试中的真实参数 `size = 98432`、`BLOCK_SIZE = 1024` 逐步演算：

1. **启动块数（Grid Size）**：
   $$\text{num\_programs} = \text{cdiv}(98432, 1024) = \left\lceil \frac{98432}{1024} \right\rceil = \left\lfloor \frac{98432 + 1023}{1024} \right\rfloor = 97$$
   因此 `pid` 的取值范围为 `0, 1, ..., 96`。
2. **前 96 个满载块（`pid = 0..95`）**：
   共覆盖 $96 \times 1024 = 98304$ 个元素（索引 `[0 .. 98303]`），块内所有 $1024$ 个通道均满足 `offsets < 98432`，`mask` 全为 `True`。
3. **第 97 个尾块（`pid = 96`）**：
   - `block_start = 96 * 1024 = 98304`；
   - `offsets = [98304, 98305, ..., 99327]`（共 1024 个偏移）；
   - 有效元素个数：$98432 - 98304 = 128$ 个（索引 `[98304 .. 98431]`，`mask = True`）；
   - 越界填充通道：$1024 - 128 = 896$ 个（索引 `[98432 .. 99327]`，`mask = False`）。

### 硬件执行语义：谓词指令（Predicated Load/Store）

在 PTX/SASS 层面，`tl.load(ptr, mask=mask)` 与 `tl.store(ptr, val, mask=mask)` 并不是用标量 `if` 跳转跳过的，而是编译为硬件**谓词寄存器（Predicate Register `P0`）**控制的访存指令：

```text
setp.lt.s32  %p1, %r_offset, %r_n_elements;   // 比较偏移是否小于 n_elements
@%p1 ld.global.f32 %f_x, [%rd_x_ptr];         // 仅当 %p1 为真时才发起 DRAM 读取
@%p1 ld.global.f32 %f_y, [%rd_y_ptr];
add.f32      %f_out, %f_x, %f_y;              // 寄存器加法无副作用，全部通道并行执行
@%p1 st.global.f32 [%rd_out_ptr], %f_out;     // 仅当 %p1 为真时才写回显存，防止踩坏相邻内存
```

<div class="callout" markdown="1">
**关键工程细节：`other` 参数在逐元素算子 vs 归约算子中的差异**

在本课中，`tl.load(x_ptr + offsets, mask=mask)` 省略了 `other` 参数（未指定掩码为 `False` 时的默认填充值）。在纯逐元素加法中这是完全安全的，因为越界通道在 `x + y` 之后同样被 `tl.store(..., mask=mask)` 屏蔽，绝不会写入输出显存，也不会影响有效通道的计算。

但在后续 **Tutorial 02（Softmax）与 Tutorial 05（LayerNorm）** 等包含块内归约（`tl.max`、`tl.sum`）的内核中，**必须显式指定 `other`**（例如 `tl.max` 需传 `other=-float('inf')`，`tl.sum` 需传 `other=0.0`），否则越界通道的未定义垃圾值（或 `NaN`）会直接污染整个归约结果！
</div>

---

## 五、Block 到 SM 的硬件调度全景图

结合启动网格配置 `grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )`，下图展示了 `add_kernel` 从宿主机发射到 GPU 物理硬件执行的完整映射路径：

```text
Host (Python / CPU)
  │  add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
  │  ① PyTorch Tensor 隐式解包为首元素设备指针 (x_ptr, y_ptr, output_ptr)
  │  ② 计算 1D Grid = (cdiv(98432, 1024),) = (97,)
  │  ③ 向当前 CUDA Stream 异步入队 Kernel，立即返回 output 句柄（不阻塞 CPU）
  ▼
GPU GigaThread Engine / Hardware Work Distributor
  │  将 97 个独立的 Program (CTA: pid = 0 .. 96) 动态派发到所有可用 SM
  ├───────────────────────────────┬───────────────────────────────┐
  ▼                               ▼                               ▼
┌───────────────────────────┐   ┌───────────────────────────┐   ┌───────────────────────────┐
│ SM 0                      │   │ SM 1                      │   │ SM k                      │
│ 执行 Program pid = 0      │   │ 执行 Program pid = 1      │   │ 执行 Tail Program pid = 96│
│ 偏移区间: [0 .. 1023]     │   │ 偏移区间: [1024 .. 2047]  │   │ 偏移区间: [98304 .. 99327]│
│ 4 Warps = 128 Threads     │   │ 4 Warps = 128 Threads     │   │ 前 128 通道 mask=True     │
│ 每线程处理 8 FP32 元素     │   │ 每线程处理 8 FP32 元素     │   │ 后 896 通道 mask=False    │
│ LDG.E.128 → FADD → STG    │   │ LDG.E.128 → FADD → STG    │   │ 谓词屏蔽越界访存           │
└─────────────┬─────────────┘   └─────────────┬─────────────┘   └─────────────┬─────────────┘
              └───────────────────────────────┼───────────────────────────────┘
                                              ▼  合并 128 B Cache Line 访存事务
                                 ┌─────────────────────────┐
                                 │  Unified L2 Cache       │
                                 └────────────┬────────────┘
                                              ▼  3 × N × 4 B 总流量 (读 x、读 y、写 out)
                                 ┌─────────────────────────┐
                                 │  GPU HBM / DRAM         │
                                 └─────────────────────────┘
```

### 关于网格 Lambda 与后端无关设备接口

1. **为什么 `grid` 要写成 `lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )`？**
   - 直接写常量元组 `(triton.cdiv(n_elements, 1024),)` 在固定参数时也能运行，但一旦为内核添加 `@triton.autotune`（如 Tutorial 03 起大量使用），`BLOCK_SIZE` 会在自动调优期间动态取多个候选值。将 `grid` 写成接收 `meta` 字典的 Lambda，使得 Triton 运行时能针对每一组候选配置动态重算网格尺寸。
   - **尾随逗号不可省略**：`(expr,)` 是 Python 的单元素元组 `Tuple[int]`；若漏掉逗号写成 `(expr)`，它只是一个普通整数 `int`，触发网格解析报错。
2. **向上取整公式 `triton.cdiv(a, b)` 的整数实现**：
   $$\texttt{triton.cdiv}(N, B) = \left\lceil \frac{N}{B} \right\rceil = \texttt{(N + B - 1) // B}$$
   它完全基于整数运算，避免了浮点除法精度问题与额外指令开销。
3. **`DEVICE = triton.runtime.driver.active.get_active_torch_device()`**：
   Triton 3.x 将底层硬件驱动抽象为可插拔的 `driver.active` 接口，从而统一支持 NVIDIA CUDA、AMD ROCm（HIP）、Intel XPU 等后端。相比硬编码 `device='cuda'`，通过活动驱动获取匹配的 `torch.device` 能确保内核编译目标与张量所在设备严格一致。

---

## 六、Roofline 性能建模与官方基准曲线深度解读

理解一个 GPU 内核是否已经“跑满硬件”，核心工具是 **Roofline 模型**。下面对 FP32 向量加法进行严格量化分析。

### 1. 算术强度（Arithmetic Intensity, AI）推导

对于长度为 $N$ 的 FP32（单元素 $4\text{ B}$）向量加法 $z = x + y$：

- **浮点计算量（FLOPs）**：每个元素执行 1 次 FP32 加法（`FADD`），总计 $N\text{ FLOP}$。
- **最小 HBM 访存字节数（当数据规模远大于 L2 Cache 时）**：
  - 读取输入 `x`：$4N\text{ B}$；
  - 读取输入 `y`：$4N\text{ B}$；
  - 写回输出 `output`：$4N\text{ B}$（注：在写分配策略下，写缺失可能先触发缓存行分配，但现代 GPU L2 对全行覆盖写具备写合并优化，行业标准以最小必要数据量 $3 \times N \times \text{sizeof}(\text{dtype}) = 12N\text{ B}$ 度量有效算法带宽）。
- **算术强度**：
  $$\text{AI}_{\text{FP32-VecAdd}} = \frac{1\text{ FLOP}}{12\text{ B}} \approx 0.0833\text{ FLOP/B}$$

将其与典型数据中心 GPU 的 FP32 硬件脊点（Ridge Point $= \text{Peak FP32 FLOPS} / \text{Peak HBM Bandwidth}$）对比：

| GPU 型号 | FP32 峰值算力 | HBM 理论峰值带宽 | FP32 脊点（Ridge Point） | VecAdd 理论算力上限（受带宽锁死） | FP32 ALU 利用率上限 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA A100 SXM (80GB) | $19.5\text{ TFLOPS}$ | $2{,}039\text{ GB/s}$ | $9.56\text{ FLOP/B}$ | $2039 \times 0.0833 \approx 0.17\text{ TFLOPS}$ | $0.87\%$ |
| NVIDIA H100 SXM (80GB) | $67.0\text{ TFLOPS}$ | $3{,}350\text{ GB/s}$ | $20.0\text{ FLOP/B}$ | $3350 \times 0.0833 \approx 0.28\text{ TFLOPS}$ | $0.42\%$ |

**结论**：由于 $0.0833 \ll 9.56$，向量加法是**极端 HBM 带宽受限（Strictly Memory-Bandwidth Bound）**的算子。优化目标不是减少算术指令，而是**用足够多的合并访存请求打满 HBM 内存控制器通道**。

### 2. 基准脚本中的带宽公式与分位数反转

官方 `benchmark` 中的核心换算代码为：

```python
gbps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
return gbps(ms), gbps(max_ms), gbps(min_ms)
```

这里有两个极易被忽视的工程要点：

1. **单位制约定**：公式乘以 $10^{-9}$ 而非 $2^{-30}$，计算的是十进制 SI 标准的 **GB/s**（每秒十亿字节），与 NVIDIA/AMD 硬件规格书标注的 HBM 带宽（如 $2{,}039\text{ GB/s}$、$3{,}350\text{ GB/s}$）口径完全一致，化简后等价于：
   $$\text{GB/s} = \frac{3 \times N \times \text{element\_size}}{t_{\text{ms}} \times 10^{6}}$$
2. **分位数上下界反转**：`triton.testing.do_bench(..., quantiles=[0.5, 0.2, 0.8])` 返回的是耗时 `(中位数 ms, 20% 分位低耗时 min_ms, 80% 分位高耗时 max_ms)`。而 `@triton.testing.perf_report` 要求返回值按 `(中心值, 下界, 上界)` 排列。因为 $\text{GB/s} \propto 1 / t$ 是单调递减函数，**高耗时 `max_ms` 对应低带宽下界，低耗时 `min_ms` 对应高带宽上界**，因此返回顺序必须反转为 `(gbps(ms), gbps(max_ms), gbps(min_ms))`。

### 3. 官方性能曲线三段硬件机制拆解

![Triton 与 PyTorch 向量加法在不同规模下的有效显存带宽对比（GB/s）](/assets/images/sphx_glr_01-vector-add_001.png)

观察上图从 $2^{12}$ 到 $2^{27}$ 的完整对数扫描曲线，可以清晰划分为三个硬件行为区间：

1. **左段：启动延迟与 SM 欠饱和区（$2^{12} \le N \le 2^{17}$，约 $4\text{K}\text{–}131\text{K}$）**
   - 当 $N = 4{,}096$、`BLOCK_SIZE = 1024` 时，整个网格仅有 $4$ 个 CTA！在一张拥有 80–132 个 SM 的 GPU 上，超过 $95\%$ 的 SM 处于完全空闲状态，且单次内核耗时仅数微秒（与 CUDA Kernel Launch 固定开销相当），因此折算带宽低于 $200\text{ GB/s}$。
2. **中段：并行度爬坡与波次填充区（$2^{18} \le N \le 2^{22}$，约 $262\text{K}\text{–}4.2\text{M}$）**
   - CTA 数量增至 $256\text{–}4{,}096$ 个，所有 SM 开始装满驻留 Warp，依靠硬件多线程切换（Latency Hiding）掩盖数百周期的 DRAM 访存延迟，有效带宽从约 $380\text{ GB/s}$ 陡峭拉升至 $1{,}250\text{ GB/s}$ 以上。
3. **右段：HBM 带宽饱和稳态区（$2^{23} \le N \le 2^{27}$，约 $8.4\text{M}\text{–}134\text{M}$）**
   - 三个 FP32 张量总占用空间达 $100\text{ MB}\text{–}1.6\text{ GB}$，彻底超出片上 L2 Cache（通常 $40\text{–}50\text{ MB}$）容量，数据完全流经片外 HBM。此时总线趋于饱和，吞吐稳定在约 $1{,}680\text{–}1{,}700\text{ GB/s}$（约达硬件理论峰值的 $82\%\text{–}88\%$），**Triton 仅凭十余行块级 Python 代码便追平了 PyTorch 高度手调的 CUDA 向量化内核**。

---

## 七、高频工程踩坑与避坑清单

<div class="callout" markdown="1">
**踩坑 1：传入非连续张量（Non-Contiguous Tensor）导致静默算错**

Triton 在接收 `torch.Tensor` 时**只提取其底层首元素指针 `data_ptr()`**，完全不知道张量的 `stride()`！如果用户传入转置张量 `x.T` 或切片视图 `x[::2]`，`add_kernel` 会按连续步长 `1` 读取内存，既不报错也会产出完全错误的结果。

**工程规范**：对于假设一维连续内存的内核，必须在宿主机封装函数开头强制检查 `assert x.is_contiguous() and y.is_contiguous()`（或在明确允许拷贝开销时调用 `.contiguous()`）；若需零拷贝支持非连续张量，则必须显式传入步长参数并在内核中计算 `offsets * stride`。
</div>

<div class="callout" markdown="1">
**踩坑 2：超大规模张量下的 `int32` 索引溢出**

在 `add_kernel` 中，`tl.program_id(0)` 默认返回 32 位有符号整数 `tl.int32`。若张量元素数超过 $2^{31} - 1 \approx 2.15 \times 10^9$（例如大词表嵌入矩阵或超大 3D 特征图），`pid * BLOCK_SIZE` 会发生 32 位整数溢出变为负数，触发非法显存访问（`CUDA_ERROR_ILLEGAL_ADDRESS`）。

**工程规范**：处理超过 21 亿元素的张量时，必须将程序 ID 显式提升为 64 位整数：`pid = tl.program_id(axis=0).to(tl.int64)`（注意：仅在确实需要时开启 64 位索引，因为 64 位地址算术会额外消耗整数寄存器与指令吞吐）。
</div>

<div class="callout" markdown="1">
**踩坑 3：基准计时忘记同步与 L2 缓存污染**

直接用 Python `time.perf_counter()` 包裹 `add(x, y)` 测出来的只是 **CPU 入队耗时**（因为内核异步执行），而非 GPU 真实运行时间！此外，如果反复对同一个小/中等张量循环调用 `add(x, y)` 而不清空 L2 Cache，后续迭代会持续命中 L2 Cache，测出远超 HBM 物理极限的“虚高带宽”。

**最佳实践**：始终优先使用 `triton.testing.do_bench`，它会自动处理（1）JIT 编译与 GPU 频率预热（Warmup）、（2）每轮计时前写入一个大于 L2 容量的缓冲区以**刷新 L2 Cache（Cold Cache Measurement）**、（3）基于硬件 CUDA Event 精确计时并计算分位数。
</div>

---

## 八、深度推导与自测思考题

{% details 思考题 1：Wave Quantization 与尾块掩码计算（已知规模与 SM 数） %}
**题目**：假设在一块拥有 $108$ 个 SM 的 A100 GPU 上运行本课的 `add_kernel`，输入向量长度 `n_elements = 100_000`，`BLOCK_SIZE = 1024`。假设每个 SM 同一时刻最多并发驻留 $16$ 个该内核的 CTA（受寄存器/线程槽位限制）。请计算：
1. 启动网格总共包含多少个 Program（CTA）？
2. 尾块（最后一个 `pid`）中有多少个通道的 `mask` 为 `True`，多少个为 `False`？
3. 此时全卡是否跑满了一整个“全卡单波次（1 Full Wave）”？如果将 `BLOCK_SIZE` 改为 `256`，会对 SM 覆盖率和发射总块数产生什么影响？

**解析**：
1. **总 CTA 数**：
   $$\text{grid}_0 = \text{cdiv}(100{,}000, 1024) = \left\lfloor \frac{100{,}000 + 1023}{1024} \right\rfloor = 98$$
   `pid` 取值为 `0 .. 97`。
2. **尾块（`pid = 97`）掩码分布**：
   - 前 $97$ 个块处理 $97 \times 1024 = 99{,}328$ 个元素；
   - 尾块有效元素数：$100{,}000 - 99{,}328 = 672$ 个通道（`mask = True`）；
   - 尾块屏蔽元素数：$1024 - 672 = 352$ 个通道（`mask = False`）。
3. **SM 利用率与 `BLOCK_SIZE` 权衡**：
   - 当 `BLOCK_SIZE = 1024` 时，全卡总共只有 $98$ 个 CTA，**甚至少于 GPU 的 $108$ 个物理 SM 数**！这意味着至少有 $108 - 98 = 10$ 个 SM 全程完全空闲，而且每个活跃 SM 上仅分到 $1$ 个 CTA（4 个 Warp），远低于充分隐藏 HBM 延迟所需的驻留并发度（通常每 SM 需 16–32 个 Warp）。
   - 若将 `BLOCK_SIZE` 缩小为 `256`，则总 CTA 数变为 $\text{cdiv}(100{,}000, 256) = 391$ 个，平均每个 SM 可分到 $3\text{–}4$ 个 CTA，显著改善中小规模下的 SM 覆盖率与延迟隐藏能力；但当向量规模很大（如 $N = 10^8$）时，过小的 `BLOCK_SIZE` 会增加块调度开销，而 `BLOCK_SIZE = 1024`（或更大）能减少总调度次数并保持充足并发。这正是中小张量和大张量最优 `BLOCK_SIZE` 不同的微架构根源。
{% enddetails %}

{% details 思考题 2：从 Vector Add 到 Fused AXPY——定量推导算子融合的带宽收益 %}
**题目**：考虑常见向量线性组合运算 $z = a \cdot x + y$（AXPY，其中 $a$ 为标量，$x, y, z$ 为长度 $N$ 的 FP32 张量）。
1. 如果在 PyTorch Eager 模式下拆成两步独立执行：`t = a * x` 与 `z = t + y`，共产生多少字节的 HBM 读写流量？其等效算术强度是多少？
2. 如果将其融合为单个 Triton 内核（加载 `x` 和 `y` 后直接在片上寄存器计算 `a * x + y` 并写回 `output`），HBM 流量降至多少字节？在完全带宽受限区间的理论加速比是多少？
3. 如果数据类型从 FP32 换成 FP16（`torch.float16`），单次 Vector Add 的算术强度如何变化？它仍然是带宽受限的吗？

**解析**：
1. **未融合两步执行（Unfused）**：
   - Kernel 1（`t = a * x`）：读 `x`（$4N\text{ B}$）+ 写中间张量 `t`（$4N\text{ B}$）$= 8N\text{ B}$；
   - Kernel 2（`z = t + y`）：读 `t`（$4N\text{ B}$）+ 读 `y`（$4N\text{ B}$）+ 写 `z`（$4N\text{ B}$）$= 12N\text{ B}$；
   - 总 HBM 流量 $= 20N\text{ B}$，总计算量 $= 2N\text{ FLOP}$（1 乘 1 加），等效算术强度 $\text{AI}_{\text{unfused}} = 2N / 20N = 0.10\text{ FLOP/B}$。
2. **融合单内核（Fused AXPY）**：
   - 消除中间张量 `t` 的写回与重读（省去 $8N\text{ B}$），总 HBM 流量 $= 12N\text{ B}$；
   - 等效算术强度 $\text{AI}_{\text{fused}} = 2N / 12N \approx 0.167\text{ FLOP/B}$；
   - 由于两者均远低于硬件脊点（严格受限于 HBM 带宽），理论执行时间与 HBM 字节数成正比，理论加速比为：
     $$\text{Speedup} = \frac{20N\text{ B}}{12N\text{ B}} = 1.67\times$$
   - 这直接揭示了 **Tutorial 02（Fused Softmax）** 的核心本质：将多遍逐元素/归约操作融合进单内核片上寄存器/SRAM 中，把 HBM 往返流量压缩至理论下界！
3. **FP16 Vector Add 的算术强度**：
   - 单元素字节数减半为 $2\text{ B}$，总流量降至 $3 \times 2N = 6N\text{ B}$，算术强度翻倍为：
     $$\text{AI}_{\text{FP16-VecAdd}} = \frac{1\text{ FLOP}}{6\text{ B}} \approx 0.167\text{ FLOP/B}$$
   - 然而现代 GPU 的 FP16 向量算力同样至少翻倍（甚至 Tensor Core 达数百 TFLOPS），FP16 脊点更高，因此 $0.167\text{ FLOP/B}$ 依然深度处于**严格 HBM 带宽受限区**；不过在相同向量长度 $N$ 下，FP16 搬运字节数减半，端到端延迟会接近 FP32 的一半（约 $2\times$ 加速）。
{% enddetails %}

{% details 思考题 3：升级生产级内核——支持 64 位索引与非连续张量防呆检查 %}
**题目**：基于官方 `01-vector-add.py`，请编写一个更健壮的生产级 `safe_add` 实现，要求：
1. 能够安全处理元素数超过 $2^{31} - 1$ 的超大一维张量（杜绝 `int32` 偏移溢出）；
2. 在宿主机入口处校验形状一致、设备一致以及内存连续性（非连续时给出明确断言错误而非静默算错）；
3. 支持任意整数步长的一维切片视图（如 `x[::2]`）时，内核签名应如何扩展？

**解析与参考实现**：

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel_strided_i64(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    stride_x,
    stride_y,
    stride_out,
    BLOCK_SIZE: tl.constexpr,
):
    # 使用 int64 避免 n_elements > 2^31 - 1 时 pid * BLOCK_SIZE 发生有符号 32 位溢出
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < n_elements

    # 显式乘以各自的一维步长，支持 x[::2] 等非连续切片而无需提前拷贝
    x = tl.load(x_ptr + offsets * stride_x, mask=mask)
    y = tl.load(y_ptr + offsets * stride_y, mask=mask)
    tl.store(output_ptr + offsets * stride_out, x + y, mask=mask)


def safe_add_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1 and y.ndim == 1, "仅支持一维张量"
    assert x.shape == y.shape, f"形状不匹配: {x.shape} vs {y.shape}"
    assert x.device == y.device, f"设备不匹配: {x.device} vs {y.device}"
    output = torch.empty_like(x)  # 默认分配为连续输出张量
    n_elements = output.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel_strided_i64[grid](
        x, y, output,
        n_elements,
        x.stride(0), y.stride(0), output.stride(0),
        BLOCK_SIZE=1024,
    )
    return output
```

**硬件性能提示**：当 `stride_x == 1` 且 `stride_y == 1` 时，若希望编译器依然能够积极生成 128-bit 向量合并加载指令（`LDG.E.128`），在生产内核中通常会为连续路径保留 `stride=1` 的编译期特化（或标记 `tl.constexpr`），因为动态运行时变量 `stride_x` 会阻止编译器在编译期证明相邻地址间距为 1，从而退化为标量 `LDG.E.32` 加载并损失部分带宽。
{% enddetails %}
