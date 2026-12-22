# Twenty metrics, one of them significant

```python
import numpy as np

rng = np.random.default_rng(0)
false, found = {"p < 0.05": 0, "Bonferroni": 0}, {"p < 0.05": 0, "Bonferroni": 0}
for _ in range(500):
    p = rng.random(200)                                # 180 ideas that do nothing ...
    p[:20] = rng.beta(0.05, 5, 20)                     # ... and 20 that work
    for rule, limit in (("p < 0.05", 0.05), ("Bonferroni", 0.05 / 200)):
        found[rule] += np.sum(p[:20] < limit)
        false[rule] += np.sum(p[20:] < limit)

for rule in found:
    print(f"{rule}: {found[rule] / 500:.1f} of 20 real effects, {false[rule] / 500:.1f} false")
```

The program prints:

```text
p < 0.05: 18.9 of 20 real effects, 8.9 false
Bonferroni: 14.6 of 20 real effects, 0.0 false
```

Look at enough segments, metrics or model variants and something will be "significant". Two ways to pay for it:

- **Bonferroni** tests each of `m` hypotheses at `α/m`. It bounds the chance of even one false claim, and misses many real effects.
- **Benjamini-Hochberg** bounds the expected *share* of false claims among those you make, the false discovery rate. It suits screening, where a few false leads are affordable.

Choosing the best of 50 hyperparameter settings on one validation set is the same problem: the winner's score is partly luck. That is one more reason for a separate test set.
