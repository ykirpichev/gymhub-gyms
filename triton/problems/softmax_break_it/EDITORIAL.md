#### The idea

Two things have to line up. A width that is not a power of two creates padding lanes, and `other=0.0` makes each
one a 0 inside `tl.max`. If every real value in the row is negative, the padding is the max, and the kernel
subtracts 0 instead of the true max. Softmax is shift-invariant, so for values like -9 to -1 the answer is still
right: the provided "every value negative" test passes. It stops being right when `exp(x - 0)` underflows. Around
`x < -104`, float32 `exp` returns 0 for every term, the sum is 0, and every output is `0 / 0 = NaN`. The true
softmax of a row of equal values is uniform: `1 / cols`.

#### A solution

```python
import torch


def make_case() -> dict:
    rows, cols = 1, 5
    X = torch.full((rows, cols), -1000.0, device="cuda")
    Y = torch.empty(rows, cols, device="cuda")
    return {"X": X, "Y": Y, "rows": rows, "cols": cols}
```

#### The fix

Load the padding with a value that cannot win a max: `other=float("-inf")`. Then `exp(-inf - m) = 0` for the
padding, so the `tl.where` is not even needed. This is the lesson's table: `-inf` under a max, `0.0` under a sum,
`+inf` under a min.

#### Why the provided tests missed it

Each test exercised one condition but never both: `4x100` has padding but a positive max; `2x1000` has padding and
a negative max, but values small enough that `exp` does not underflow; `2x512` has huge negative values but no
padding. Bugs at the intersection of two conditions are the ones random tests rarely find. When you review a
kernel, list the conditions under which each line matters, then write one test for their intersection.
