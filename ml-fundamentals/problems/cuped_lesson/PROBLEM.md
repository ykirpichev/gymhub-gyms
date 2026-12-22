# Subtract what you already knew

```python
import numpy as np

rng = np.random.default_rng(0)
before = rng.gamma(2, 50, 4000)                        # spending before the test
arm = rng.integers(0, 2, 4000)
after = 0.8 * before + rng.normal(20, 30, 4000) + 3 * arm   # the true effect is 3


def report(name, y):
    a, b = y[arm == 0], y[arm == 1]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    print(f"{name}: effect {b.mean() - a.mean():.2f} +/- {1.96 * se:.2f}")


theta = np.cov(before, after)[0, 1] / before.var(ddof=1)
report("raw", after)
report("adjusted", after - theta * (before - before.mean()))
```

The program prints:

```text
raw: effect 0.29 +/- 4.04
adjusted: effect 2.20 +/- 1.85
```

Most of the variance in spending is that some people always spend more. That was known *before* the test. **CUPED** subtracts the part that the past predicts, `y − θ(x − x̄)`. Randomization makes `x` the same on average in both arms, so the effect stays the same and only the noise goes away.

With the best `θ = cov(x, y) / var(x)`, the variance shrinks by the factor `1 − ρ²`. A correlation of 0.8 leaves 36% of it, as if the test had 2.8 times as many users.

`x` must be measured before the treatment starts. A covariate from during the test may contain part of the effect, and subtracting it subtracts the effect.
