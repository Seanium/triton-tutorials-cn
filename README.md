# Triton & Gluon 官方教程（中文双版本学习站）

基于 [triton-lang/triton](https://github.com/triton-lang/triton/tree/main/python/tutorials) 与 [Triton Official Tutorials](https://triton-lang.org/main/getting-started/tutorials/)（2026 主干最新版）构建的中文双版本学习站。严格逐篇展开全部 **11 篇 Triton 核心教程（01–11）** 与 **14 篇 Gluon 底层方言教程（G01–G14）**，双版本共 **52 页**，完整保留全部官方可运行源码与注释，并在交互精学版深入展开 SRAM/L2 分块、TMA、WGMMA、Blackwell `tcgen05`、TMEM、微缩放 FP4/FP8 与 2-CTA 协同计算推导。

## 在线阅读

- 交互精学版：https://seanium.github.io/triton-tutorials-cn/guide/
- 源码精译版：https://seanium.github.io/triton-tutorials-cn/

## 教程目录（26 节 / 双版本共 52 页）

- **模块 I · Triton 核心编程教程（01–07）**：Vector Add、Fused Softmax、Matrix Multiplication (L2 Swizzle)、Low-Memory Dropout、LayerNorm、Fused FlashAttention、Extern Libdevice Functions
- **模块 II · Triton 前沿内核工程（08–11）**：Grouped GEMM、Persistent Matmul (TMA/Hopper/Blackwell)、Block-Scaled Matmul (MXFP8/MXFP4/NVFP4)、Programmatic Dependent Launch (PDL)
- **模块 III · Gluon 底层方言与内存布局（G01–G06）**：Gluon 导论、显式张量布局（Blocked/Swizzled/Linear Layout）、`cp.async` 异步拷贝、TMA 张量拷贝、Hopper WGMMA、Blackwell `tcgen05` 与 TMEM
- **模块 IV · Gluon Blackwell 极限优化（G07–G14）**：持久内核流水线、Warp Specialization、TMA Gather/Scatter、`tcgen05.cp`、`tcgen05.mma.scaled` 微缩放矩阵乘、Cluster Launch Control (CLC)、TMA Im2col 卷积、2-CTA / Multi-CTA 协同 GEMM

## 本地构建

```bash
npm install
npm run build
```
