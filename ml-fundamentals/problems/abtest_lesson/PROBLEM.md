# Size the test before you start

```python
import numpy as np

rng = np.random.default_rng(0)
false_alarm = {"once, at the end": 0, "every day": 0}
for _ in range(2000):                                  # 2,000 tests where A and B are identical
    a = rng.binomial(500, 0.1, 20).cumsum()            # conversions after each of 20 days
    b = rng.binomial(500, 0.1, 20).cumsum()
    n = 500 * np.arange(1, 21)
    pooled = (a + b) / (2 * n)
    z = np.abs(a - b) / n / np.sqrt(2 * pooled * (1 - pooled) / n)
    false_alarm["once, at the end"] += z[-1] > 1.96
    false_alarm["every day"] += np.any(z > 1.96)

for when, hits in false_alarm.items():
    print(f"look {when}: {hits / 2000:.1%} false alarms")
```

The program prints:

```text
look once, at the end: 4.7% false alarms
look every day: 24.6% false alarms
```

A p-value below 0.05 happens 5% of the time when nothing changed, if you look **once**. Stopping at the first significant day raises that a lot. Fix the sample size first, or use a sequential test designed for repeated looks.

To detect a change from `p₁` to `p₂`, with `δ = p₂ − p₁`, each arm needs about

$$n \approx \frac{(1.96 + 0.84)^2\,[p_1(1-p_1) + p_2(1-p_2)]}{\delta^2}$$

for 5% significance and 80% power, the chance to detect the effect if it exists. Halving `δ` quadruples `n`.

A **p-value** is the probability of a result at least this extreme *if there were no effect*. It isn't the probability that there is no effect, and it says nothing about size. Report the effect with its interval.
