#### The idea
Per token: load the angle row once, rotate every head's two halves, store both halves.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(x, cos, sin, y, H, D, BLOCK_H: tl.constexpr, BLOCK_HALF: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    half = D // 2
    h = tl.arange(0, BLOCK_H)[:, None]
    i = tl.arange(0, BLOCK_HALF)[None, :]
    mask = (h < H) & (i < half)
    c = tl.load(cos + t * half + i, mask=i < half)
    s = tl.load(sin + t * half + i, mask=i < half)
    base = t * H * D + h * D
    x1 = tl.load(x + base + i, mask=mask)
    x2 = tl.load(x + base + half + i, mask=mask)
    tl.store(y + base + i, x1 * c - x2 * s, mask=mask)
    tl.store(y + base + half + i, x2 * c + x1 * s, mask=mask)


def solve(X, cos, sin, Y, T, H, D):
    rope_kernel[(T,)](X, cos, sin, Y, H, D,
                      BLOCK_H=triton.next_power_of_2(H), BLOCK_HALF=triton.next_power_of_2(D // 2))
```

#### What it costs
8 bytes per element of `X` plus the tables, which hit in cache.

#### Against torch.compile
A tie with the compiled fusion.

#### Pitfalls
- Rotating interleaved pairs: here the pairs are the two halves.
- Masking only one dimension of the 2D block.
