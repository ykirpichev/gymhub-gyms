#### The idea
One block of a row per program: gate, up value, `g * sigmoid(g) * u`.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(x, y, cols, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < cols
    g = tl.load(x + r * 2 * cols + offs, mask=mask)
    u = tl.load(x + r * 2 * cols + cols + offs, mask=mask)
    tl.store(y + r * cols + offs, g * tl.sigmoid(g) * u, mask=mask)


def solve(X, Y, rows, cols):
    BLOCK = 1024
    swiglu_kernel[(rows, triton.cdiv(cols, BLOCK))](X, Y, cols, BLOCK=BLOCK)
```

#### What it costs
12 bytes per output. Memory-bound.

#### Against torch.compile
A tie with the compiled fusion.

#### Pitfalls
- Reading the up value from the next row: it is `cols` past the gate in the same row, which is `2 * cols` long.
- Using `exp` on large negative `g` without care: `tl.sigmoid` handles it.
