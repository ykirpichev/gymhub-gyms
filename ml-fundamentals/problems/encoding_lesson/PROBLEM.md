# A category that remembers its label

```python
import numpy as np

rng = np.random.default_rng(0)
y = rng.integers(0, 2, 1000)                           # coin flips
merchant = rng.integers(0, 600, 1000)                  # 600 merchants, about 2 rows each

count = np.bincount(merchant, minlength=600)
total = np.bincount(merchant, weights=y, minlength=600)
encoded = total[merchant] / count[merchant]            # the mean label of the merchant
print("naive:", round(np.corrcoef(encoded, y)[0, 1], 2))

others = count[merchant] - 1                           # the same mean without the row's own label
keep = others > 0
honest = (total[merchant] - y)[keep] / others[keep]
print("own label removed:", round(np.corrcoef(honest, y[keep])[0, 1], 2))
```

The program prints:

```text
naive: 0.71
own label removed: 0.02
```

Trees and linear models handle a column with 100,000 merchants badly. **Target encoding** replaces each merchant with its average label, one informative number. Computed on the training rows themselves, that average contains the row's own label. For a merchant with one row it *is* the label.

Compute it **out of fold**: a row's encoding uses only the rows of the other folds. Then **smooth** it, because an average of two rows is mostly luck:

`encoding = (sum of labels + m · prior) / (count + m)`

This is the posterior mean with `m` imaginary rows at the overall average. A merchant you have never seen gets the prior.

Removing just the row itself, as above, isn't enough for training. The remaining average is slightly *lower* when the row's label is 1, and a tree can decode that difference.
