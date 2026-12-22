# A metric is an estimate

```python
import numpy as np

rng = np.random.default_rng(0)
n = 400
hard = rng.random(n) < 0.15                            # both models fail on hard rows
a = np.where(hard, rng.random(n) < 0.10, rng.random(n) < 0.98).astype(float)
b = np.where(hard, rng.random(n) < 0.05, rng.random(n) < 0.96).astype(float)

print("accuracy", a.mean(), b.mean(), " SE of one:", round(np.sqrt(a.mean() * (1 - a.mean()) / n), 4))

rows = rng.integers(0, n, (2000, n))                   # resampled test sets
together = (a[rows] - b[rows]).mean(axis=1)            # the same rows for both models
apart = a[rows].mean(axis=1) - b[rng.permutation(rows)].mean(axis=1)
print("SE of the difference: paired", together.std().round(4), " unpaired", apart.std().round(4))
```

The program prints:

```text
accuracy 0.8575 0.835  SE of one: 0.0175
SE of the difference: paired 0.0122  unpaired 0.0251
```

An accuracy on `n` independent rows has standard error `sqrt(p(1 − p)/n)`. The 95% interval is about two standard errors on each side, and halving it takes four times as many rows.

Two models tested on the **same** rows fail on many of the same rows. The difficulty of the rows cancels in the difference, so its error is smaller than two separate intervals suggest. Overlapping intervals therefore don't prove that two models are equal: test the difference.

The **bootstrap** works for any metric. Resample whole test rows with replacement, recompute the difference, and read the interval from the percentiles. If rows come in groups (several per user), resample the groups. It measures only the luck of the test set; the luck of the training seed needs retraining.
