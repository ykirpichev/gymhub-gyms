# Does 0.9 mean 90%?

```python
import numpy as np

rng = np.random.default_rng(0)
true_logit = rng.normal(0, 1.5, 20_000)
y = rng.random(20_000) < 1 / (1 + np.exp(-true_logit))
logit = 3 * true_logit                                 # an overconfident model, same ranking

for temperature in (1, 3):
    p = 1 / (1 + np.exp(-logit / temperature))
    high = (p > 0.9) & (p < 0.95)
    print(f"T={temperature}: says {p[high].mean():.2f}, happens {y[high].mean():.2f}")
```

The program prints:

```text
T=1: says 0.93, happens 0.71
T=3: says 0.92, happens 0.92
```

A model is **calibrated** if events it gives 90% happen 90% of the time. AUC and accuracy don't check this: both columns above come from models with the same ranking and the same decisions at 0.5. It matters as soon as a probability is multiplied by money or compared with a cost.

Group predictions into bins and compare the mean confidence with the observed frequency in each: that is a **reliability diagram**. The **expected calibration error** (ECE) averages the gaps, weighted by bin size. It depends on the bins, so report log loss or the Brier score next to it.

**Temperature scaling** divides the logits by one number `T`, fitted on validation data to minimize log loss. It can't change which class wins, so accuracy stays the same. Fit it on held-out rows: on training rows the model is right too often, and `T` comes out too small.
