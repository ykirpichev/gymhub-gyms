# How large a batch is worth it?

```python
import numpy as np

rng = np.random.default_rng(0)
true_gradient = np.full(100, 0.1)                      # squared length 1
example_noise = 2.0                                    # per coordinate and example

for batch in (1, 100, 10_000):
    g = true_gradient + rng.normal(0, example_noise / np.sqrt(batch), 100)
    cosine = g @ true_gradient / np.linalg.norm(g) / np.linalg.norm(true_gradient)
    print(f"batch {batch:6}: cosine with the true gradient {cosine:.2f}")
```

The program prints:

```text
batch      1: cosine with the true gradient 0.14
batch    100: cosine with the true gradient 0.43
batch  10000: cosine with the true gradient 0.97
```

A mini-batch gradient is the true gradient plus noise whose variance falls as `1/B`. With small batches, doubling `B` makes the direction much better, so you can also double the learning rate and halve the number of steps: the **linear scaling rule**. Once the direction is nearly exact, a larger batch buys nothing.

The turning point is the **gradient noise scale**, `B* = tr(Σ) / ‖G‖²`: total variance of one example's gradient over the squared length of the true gradient. Here it is `100 · 4 / 1 = 400`. Below it larger batches save time almost for free. Far above it they waste compute.

`‖G‖²` shrinks as training converges, so the useful batch size grows during a run.
