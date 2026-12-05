#### The idea
Load the id, convert it, copy one row.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def embedding_kernel(ids, table, out, D, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    row = tl.load(ids + i).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    tl.store(out + i.to(tl.int64) * D + offs, tl.load(table + row * D + offs, mask=mask), mask=mask)


def solve(ids, table, out, N, V, D):
    embedding_kernel[(N,)](ids, table, out, D, BLOCK_D=triton.next_power_of_2(D))
```

#### What it costs
`8 D` bytes per token plus the id. Memory-bound.

#### Against torch.compile
A tie with the compiled gather.

#### Pitfalls
- Using the float id as an offset.
- 32-bit overflow of `row * D` for big tables.
