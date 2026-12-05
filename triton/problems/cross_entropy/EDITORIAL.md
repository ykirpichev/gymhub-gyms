#### The idea
Chunked online log-sum-exp per row, then subtract the target's logit.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def cross_entropy_kernel(logits, targets, loss, V, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * V
    offs = tl.arange(0, BLOCK)
    m = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)  # running maximum per lane
    s = tl.zeros((BLOCK,), dtype=tl.float32)                # running sum of exp(x - m) per lane
    for start in range(0, V, BLOCK):
        x = tl.load(base + start + offs, mask=start + offs < V, other=float("-inf"))
        m_new = tl.maximum(m, x)
        # Lanes that have seen nothing yet keep m = -inf; avoid exp(-inf - -inf) = nan.
        s = s * tl.where(m == m_new, 1.0, tl.exp(m - m_new)) + tl.where(x == float("-inf"), 0.0, tl.exp(x - m_new))
        m = m_new
    row_max = tl.max(m, axis=0)
    total = tl.sum(s * tl.where(m == float("-inf"), 0.0, tl.exp(m - row_max)), axis=0)
    target = tl.load(targets + row).to(tl.int64)
    tl.store(loss + row, row_max + tl.log(total) - tl.load(base + target))


def solve(logits, targets, loss, rows, V):
    BLOCK = min(4096, triton.next_power_of_2(V))
    cross_entropy_kernel[(rows,)](logits, targets, loss, V, BLOCK=BLOCK)
```

#### What it costs
One read of the logits, `4 · rows · V` bytes.

#### Against torch.compile
One pass against about two: up to 2x on large vocabularies.

#### Pitfalls
- `nan` from lanes that never saw a value.
- Reading the whole row as one block for 50,000 columns: it spills.
