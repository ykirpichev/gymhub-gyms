# Average trees, and test them for free

```python
import numpy as np

rng = np.random.default_rng(0)
n = 10_000
drawn = rng.integers(0, n, n)                          # n rows with replacement
print("left out:", round(1 - len(np.unique(drawn)) / n, 3))

for rho in (0.0, 0.3):                                 # correlation between trees
    shared = rng.normal(size=(20_000, 1)) * np.sqrt(rho)
    own = rng.normal(size=(20_000, 50)) * np.sqrt(1 - rho)
    print(f"rho {rho}: variance of the mean of 50 trees {np.var((shared + own).mean(axis=1)):.3f}")
```

The program prints:

```text
left out: 0.365
rho 0.0: variance of the mean of 50 trees 0.020
rho 0.3: variance of the mean of 50 trees 0.318
```

**Bagging** trains each tree on a bootstrap sample and averages the predictions. If every tree has variance `σ²` and two trees have correlation `ρ`, the average of `B` trees has variance

$$\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2.$$

More trees shrink only the second term. A **random forest** attacks the first one: each split may look at a random subset of the features, so the trees make different mistakes. Adding trees never overfits; it only stops helping.

A row is missing from about `1/e ≈ 37%` of the bootstrap samples. Let only those trees vote on it, and you have an honest prediction for every training row without a validation set. That is the **out-of-bag** error.
