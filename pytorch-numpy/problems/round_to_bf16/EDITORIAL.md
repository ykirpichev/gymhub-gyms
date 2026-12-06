#### The idea
A float32 is `sign | exponent (8) | mantissa (23)`. BF16 keeps the first 16 bits, so its mantissa is the top 7 of
those 23. Rounding the 32-bit pattern as an integer to a multiple of $2^{16}$ rounds the float, because within
one exponent the bit patterns are evenly spaced numbers, and a mantissa carry into the exponent moves to the
next binade, which is also correct.

#### A solution
```python
import numpy as np


def solve(values):
    x = np.asarray(values, dtype=np.float32)
    bits = x.view(np.uint32).astype(np.uint64)
    lsb = (bits >> 16) & 1                       # the last bit we keep
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000    # round half to even, then drop 16 bits
    return bits.astype(np.uint32).view(np.float32).astype(np.float64).tolist()
```

#### Why the constant works
The dropped part `d` is in $[0, 2^{16})$. Adding `0x7FFF` ($2^{15} - 1$) carries into bit 16 when
$d \ge 2^{15} + 1$, that is, strictly more than half. At exactly half ($d = 2^{15}$) it carries only if `lsb` adds
the missing 1, which happens when the kept part is odd: so ties go to the even neighbour. The sign bit is never
touched, which is why negative numbers round symmetrically. This is how PyTorch and most libraries convert to
BF16 on the CPU.

#### Pitfalls
- Truncating (`bits & 0xFFFF0000`): always rounds toward zero, a systematic bias.
- Doing the addition in `uint32` without care: the largest values overflow the integer and wrap around.
- Comparing with `float(x)` instead of float32: the input must be rounded to float32 first.
