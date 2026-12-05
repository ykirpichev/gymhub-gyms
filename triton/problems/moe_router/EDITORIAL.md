#### The idea
A block of tokens by all experts: max and its index, mask it, max and its index again, a two-way softmax.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def router_kernel(logits, weights, ids, T, E, BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_E)
    rmask = rows < T
    x = tl.load(logits + rows[:, None].to(tl.int64) * E + cols[None, :],
                mask=rmask[:, None] & (cols[None, :] < E), other=float("-inf"))
    # First choice: the maximum and the first column that holds it.
    m1 = tl.max(x, axis=1)
    i1 = tl.min(tl.where(x == m1[:, None], cols[None, :], BLOCK_E), axis=1)
    # Second choice: the maximum once the first column is removed.
    x2 = tl.where(cols[None, :] == i1[:, None], float("-inf"), x)
    m2 = tl.max(x2, axis=1)
    i2 = tl.min(tl.where(x2 == m2[:, None], cols[None, :], BLOCK_E), axis=1)
    # softmax over the two: w1 = 1 / (1 + exp(m2 - m1)), and m2 <= m1 so nothing overflows.
    e = tl.exp(m2 - m1)
    w1 = 1.0 / (1.0 + e)
    tl.store(weights + rows * 2, w1, mask=rmask)
    tl.store(weights + rows * 2 + 1, e * w1, mask=rmask)
    tl.store(ids + rows * 2, i1.to(tl.int32), mask=rmask)
    tl.store(ids + rows * 2 + 1, i2.to(tl.int32), mask=rmask)


def solve(logits, weights, ids, T, E):
    BLOCK_E = max(2, triton.next_power_of_2(E))
    BLOCK_T = max(1, 4096 // BLOCK_E)
    router_kernel[(triton.cdiv(T, BLOCK_T),)](logits, weights, ids, T, E, BLOCK_T=BLOCK_T, BLOCK_E=BLOCK_E)
```

#### What it costs
`4 T E` bytes read, `16 T` written. Memory-bound.

#### Against torch.compile
One pass and no general top-k machinery.

#### Pitfalls
- Taking the second maximum without removing the first: you get the same expert twice.
- Computing the softmax over all `E` experts instead of the two chosen ones.
