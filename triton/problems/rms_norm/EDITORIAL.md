#### The idea
Load the row, mean of squares, scale, store.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(x, w, y, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    v = tl.load(x + row * cols + offs, mask=mask, other=0.0)
    ms = tl.sum(v * v, axis=0) / cols
    out = v * tl.rsqrt(ms + eps) * tl.load(w + offs, mask=mask)
    tl.store(y + row * cols + offs, out, mask=mask)


def solve(X, weight, Y, rows, cols, eps):
    rms_norm_kernel[(rows,)](X, weight, Y, cols, eps, BLOCK=triton.next_power_of_2(cols))
```

#### What it costs
8 bytes per element plus the weights.

#### Against torch.compile
A tie with the compiled fused kernel; the next track fuses the residual add as well.

#### Pitfalls
- Dividing by `BLOCK` instead of `cols`.
- Forgetting `eps`: a row of zeros becomes `inf`.
