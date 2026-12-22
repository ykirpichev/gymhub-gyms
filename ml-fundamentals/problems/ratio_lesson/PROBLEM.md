# Clicks per view is not a proportion

```python
import numpy as np

rng = np.random.default_rng(0)


def experiment(users=1000):
    views = rng.geometric(0.05, users)                 # a few users view a lot
    taste = rng.beta(0.5, 4.5, users)                  # each user has their own click rate
    return rng.binomial(views, taste), views


ctrs = []
for _ in range(1000):
    clicks, views = experiment()
    ctrs.append(clicks.sum() / views.sum())

p, n = ctrs[-1], views.sum()
print("true spread", np.std(ctrs).round(4), " binomial formula", np.sqrt(p * (1 - p) / n).round(4))
```

The program prints:

```text
true spread 0.0057  binomial formula 0.0021
```

The test assigns **users**, but the metric counts **views**. Views of one user are alike, so 20,000 views from 1,000 users carry much less information than 20,000 independent ones. The binomial formula ignores that, and "significant" results pile up in tests without any effect.

Analyse at the level you randomized. Per user you have a pair (clicks, views), and the metric is a ratio of two means, `R = c̄ / v̄`. The **delta method** linearizes the ratio: the variance of `R` is about the variance of the mean of

`(clicks − R · views) / v̄`

over users. Each user contributes one number, so the usual formula for the standard error of a mean applies. Bootstrapping users gives the same answer with more computing.
