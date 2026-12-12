#### The idea
Rounding happens after every operation, so the simulation must cast after every operation. In FP16 the
weight's neighbours near 1 are $1 - 2^{-11}$ and $1 + 2^{-10}$; an update of $10^{-4}$ is less than half of either
gap and is lost each time. In FP32 the update survives, and the drift adds up.

#### A solution
```python
import numpy as np


def solve(w0: float, grads: list[float], lr: float) -> list[float]:
    w16 = np.float16(w0)
    w32 = np.float32(w0)
    for g in grads:
        w16 = np.float16(w16 - np.float16(lr * g))
        w32 = np.float32(w32 - np.float32(lr * g))
    return [float(w16), float(w32), float(np.float16(w32))]
```

#### What it means in practice
Mixed-precision training keeps an FP32 copy of the weights (4 bytes per parameter) and the optimizer updates
that copy. The forward and backward read a 16-bit cast. The extra memory is part of the 16 bytes per parameter
that the DDP track's ZeRO exercise adds up. The small weight in the last test shows the other side: relative
precision is what matters, and FP16 is fine when the update is not tiny relative to the weight.

#### Pitfalls
- Doing the arithmetic in Python floats and casting only at the end: that is a float64 simulation.
