#### The idea
Whole row in one block: max, exponentials, sum, divide.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x, y, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    v = tl.load(x + row * cols + offs, mask=mask, other=float("-inf"))
    e = tl.exp(v - tl.max(v, axis=0))
    tl.store(y + row * cols + offs, e / tl.sum(e, axis=0), mask=mask)


def solve(X, Y, rows, cols):
    softmax_kernel[(rows,)](X, Y, cols, BLOCK=triton.next_power_of_2(cols))
```

#### What it costs
8 bytes per element. Memory-bound when the row fits in registers.

#### Against torch.compile
Tie the compiled kernel.

#### Pitfalls
- Masked lanes loading 0: they raise the sum.
- Skipping the max subtraction.
