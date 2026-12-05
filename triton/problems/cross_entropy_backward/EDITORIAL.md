#### The idea
An online log-sum-exp pass, then a pass that writes the scaled softmax with the target correction.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def ce_bwd_kernel(logits, targets, dlogits, V, inv_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * V
    offs = tl.arange(0, BLOCK)
    # Pass 1: online max and sum of exponentials, one lane per column of the chunk.
    m = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, V, BLOCK):
        x = tl.load(logits + base + start + offs, mask=start + offs < V, other=float("-inf"))
        m_new = tl.maximum(m, x)
        s = s * tl.where(m == m_new, 1.0, tl.exp(m - m_new)) + tl.where(x == float("-inf"), 0.0, tl.exp(x - m_new))
        m = m_new
    row_max = tl.max(m, axis=0)
    total = tl.sum(s * tl.where(m == float("-inf"), 0.0, tl.exp(m - row_max)), axis=0)
    scale = inv_rows / total
    target = tl.load(targets + row)
    # Pass 2: write softmax / rows, minus 1 / rows at the target.
    for start in range(0, V, BLOCK):
        cols = start + offs
        mask = cols < V
        x = tl.load(logits + base + cols, mask=mask, other=0.0)
        g = tl.exp(x - row_max) * scale - tl.where(cols == target, inv_rows, 0.0)
        tl.store(dlogits + base + cols, g, mask=mask)


def solve(logits, targets, dlogits, rows, V):
    BLOCK = min(4096, triton.next_power_of_2(V))
    ce_bwd_kernel[(rows,)](logits, targets, dlogits, V, 1.0 / rows, BLOCK=BLOCK)
```

#### What it costs
Two reads and one write of `rows × V` floats: 12 bytes per element.

#### Against torch.compile
As few bytes as an unfused gradient can move.

#### Pitfalls
- Dividing by `V` instead of `rows`.
- Forgetting the minus one at the target.
- `nan` from lanes that only saw `-inf`.
