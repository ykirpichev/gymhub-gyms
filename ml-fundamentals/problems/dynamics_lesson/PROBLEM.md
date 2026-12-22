# What one gradient step does

```python
import numpy as np

curvature = np.array([10.0, 0.5])                      # a steep and a flat direction

for lr in (0.05, 0.19, 0.21):
    w = np.array([1.0, 1.0])
    for _ in range(40):
        w = w - lr * curvature * w                     # the gradient of 0.5 * curvature * w^2
    print(f"lr {lr}: steep {w[0]:.3g}  flat {w[1]:.3g}")
```

The program prints:

```text
lr 0.05: steep 9.09e-13  flat 0.363
lr 0.19: steep 0.0148  flat 0.0184
lr 0.21: steep 45.3  flat 0.0118
```

Along a direction with curvature `λ`, a step multiplies the distance to the minimum by `1 − ηλ`. It converges only if `η < 2/λ`. The **largest** curvature therefore sets the highest stable learning rate, and the **smallest** sets how long training takes. Their ratio is the condition number `κ`.

Plain gradient descent needs a number of steps proportional to `κ`. Tuned **momentum** (`v = μv + g`, `w = w − ηv`) needs about `√κ`. With `μ = 0.9` a steady gradient builds up to steps ten times larger, so lower `η` when you turn momentum on.

**Adam** divides each coordinate by the running size of its gradients, which evens out scales between embeddings, norms and attention weights. In the first steps that running estimate rests on very few gradients. **Warmup** keeps the steps small until it settles. Standardized features and normalization layers attack the same problem from the other side: they make `κ` smaller.
