#### The idea
One row per program: add, store the sum, normalize the sum still in registers, store.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_rms_norm_kernel(x, r, w, h, y, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    s = tl.load(x + row * cols + offs, mask=mask, other=0.0) + tl.load(r + row * cols + offs, mask=mask, other=0.0)
    tl.store(h + row * cols + offs, s, mask=mask)          # the new residual stream
    ms = tl.sum(s * s, axis=0) / cols
    out = s * tl.rsqrt(ms + eps) * tl.load(w + offs, mask=mask)
    tl.store(y + row * cols + offs, out, mask=mask)


def solve(X, R, weight, H, Y, rows, cols, eps):
    BLOCK = triton.next_power_of_2(cols)
    add_rms_norm_kernel[(rows,)](X, R, weight, H, Y, cols, eps, BLOCK=BLOCK, num_warps=8 if BLOCK >= 4096 else 4)
```

#### What it costs
16 bytes per element plus the weights.

#### Against torch.compile
A tie with `torch.compile`, and about 1.5x fewer bytes than the unfused two steps.

#### Pitfalls
- Reloading `H` from memory for the normalization.
- Forgetting that `H` is an output too.
