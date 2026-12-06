在本教程中，你将编写一个显存高效（memory-efficient）的 Dropout 实现，其随机状态仅由单个 `int32` 类型的种子（seed）构成。这与更传统的 Dropout 实现截然不同——传统实现的状态通常由一个与输入张量形状完全相同的位掩码（bit mask）张量构成。

通过本教程，你将学习到：

- 使用 PyTorch 编写朴素（naive）Dropout 实现的局限性。
- Triton 中的并行伪随机数生成（parallel pseudo-random number generation）。

> **上游源码**：本页完整对应官方 [`tutorials/04-low-memory-dropout.py`](https://github.com/triton-lang/triton/blob/main/python/tutorials/04-low-memory-dropout.py)，下文保留全部官方说明与逐字可运行代码。

## 基线实现（Baseline）

**Dropout** 算子最早在 [SRIVASTAVA2014] 中被提出，用于在低数据量场景下提升深度神经网络的性能（即正则化，regularization）。

它接收一个向量作为输入，并输出一个同形状的向量。输出中的每个标量都以概率 $p$ 被置为零，否则直接从输入中复制。这迫使网络在仅能获取输入中 $1 - p$ 比例标量的情况下依然保持良好表现。

在评估（evaluation）阶段，我们希望发挥网络的全部能力，因此会令 $p = 0$。如果朴素地直接这样切换，会导致输出的范数（norm）增大（这可能会带来负面影响，例如人为降低输出 Softmax 的温度）。为避免这一问题，我们在训练阶段将保留下来的输出乘以 $\frac{1}{1 - p}$，从而无论 Dropout 概率 $p$ 取何值，都能保持输出范数的一致性。

下面先来看一下基线（baseline）实现。

```python
import tabulate
import torch

import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()


@triton.jit
def _dropout(
    x_ptr,  # pointer to the input
    x_keep_ptr,  # pointer to a mask of 0s and 1s
    output_ptr,  # pointer to the output
    n_elements,  # number of elements in the `x` tensor
    p,  # probability that an element of `x` is changed to zero
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # Load data
    x = tl.load(x_ptr + offsets, mask=mask)
    x_keep = tl.load(x_keep_ptr + offsets, mask=mask)
    # The line below is the crucial part, described in the paragraph above!
    output = tl.where(x_keep, x / (1 - p), 0.0)
    # Write-back output
    tl.store(output_ptr + offsets, output, mask=mask)


def dropout(x, x_keep, p):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    _dropout[grid](x, x_keep, output, n_elements, p, BLOCK_SIZE=1024)
    return output


# Input tensor
x = torch.randn(size=(10, ), device=DEVICE)
# Dropout mask
p = 0.5
x_keep = (torch.rand(size=(10, ), device=DEVICE) > p).to(torch.int32)
#
output = dropout(x, x_keep=x_keep, p=p)
print(tabulate.tabulate([
    ["input"] + x.tolist(),
    ["keep mask"] + x_keep.tolist(),
    ["output"] + output.tolist(),
]))
```

## 基于种子的低显存 Dropout（Seeded Dropout）

上述基线 Dropout 实现虽然可以正常工作，但在工程使用上颇为棘手。首先，我们必须将整个 Dropout 掩码张量保存下来以供反向传播（backpropagation）使用。其次，当启用激活重计算 / 梯度检查点（recompute / checkpointing）时，Dropout 的随机状态管理会变得非常复杂（例如可以参考 [PyTorch Checkpoint 文档](https://pytorch.org/docs/stable/checkpoint.html) 中关于 `preserve_rng_state` 的大量注意事项）。在本教程中，我们将介绍一种替代实现方案，它具有三大优势：

1. **更小的显存占用**（smaller memory footprint）；
2. **更少的数据搬运**（requires less data movement）；
3. **大幅简化跨多次内核调用持久化随机性的状态管理**（simplifies the management of persisting randomness across multiple invocations of the kernel）。

在 Triton 中进行伪随机数生成非常简单！在本教程中，我们将使用 `triton.language.rand` 函数：给定一个随机种子（seed）和一块 `int32` 类型的偏移量（offsets），它会生成一块在 $[0, 1)$ 区间上均匀分布的 `float32` 数值。如果你有进一步需求，Triton 也提供了其他随机数生成策略（参见官方文档 *Random Number Generation* 章节）。

<div class="callout" markdown="1">
**注（Note）**：Triton 的伪随机数生成器（PRNG）实现基于 **Philox** 算法（详见 [SALMON2011]）。
</div>

下面将上述思路完整整合到一起：

```python
@triton.jit
def _seeded_dropout(
    x_ptr,
    output_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    # compute memory offsets of elements handled by this instance
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # load data from x
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # randomly prune it
    random = tl.rand(seed, offsets)
    x_keep = random > p
    # write-back
    output = tl.where(x_keep, x / (1 - p), 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)


def seeded_dropout(x, p, seed):
    output = torch.empty_like(x)
    assert x.is_contiguous()
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    _seeded_dropout[grid](x, output, n_elements, p, seed, BLOCK_SIZE=1024)
    return output


x = torch.randn(size=(10, ), device=DEVICE)
# Compare this to the baseline - dropout mask is never instantiated!
output = seeded_dropout(x, p=0.5, seed=123)
output2 = seeded_dropout(x, p=0.5, seed=123)
output3 = seeded_dropout(x, p=0.5, seed=512)

print(
    tabulate.tabulate([
        ["input"] + x.tolist(),
        ["output (seed = 123)"] + output.tolist(),
        ["output (seed = 123)"] + output2.tolist(),
        ["output (seed = 512)"] + output3.tolist(),
    ]))
```

大功告成（Et Voilà）！我们得到了一个 Triton 内核：只要传入相同的随机种子 `seed`，它就能确定性地施加完全相同的 Dropout 掩码，且全程无需在显存中物化任何掩码张量！如果你想进一步探索伪随机性在 GPU 编程中的应用，推荐阅读 Triton 源码中的 `python/triton/language/random.py`。

## 官方课后练习（Exercises）

1. 将上述内核扩展到二维矩阵上，并使用一个种子向量（vector of seeds）——每一行对应一个独立的随机种子。
2. 增加对非连续步长（striding）的支持。
3. **（进阶挑战）** 实现一个稀疏 Johnson-Lindenstrauss 变换（sparse Johnson-Lindenstrauss transform）内核，每次执行时基于随机种子动态即时生成投影矩阵（on the fly），避免将其物化到显存中。

## 参考文献（References）

- **[SALMON2011]** John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, SC 2011.
- **[SRIVASTAVA2014]** Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov, *"Dropout: A Simple Way to Prevent Neural Networks from Overfitting"*, JMLR 2014.
