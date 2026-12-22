# A perfect score on random labels

```python
import numpy as np

rng = np.random.default_rng(2)
X = rng.normal(size=(60, 5000))                        # noise
y = np.repeat([-1, 1], 30)                             # labels unrelated to X


def pick(rows):                                        # the 20 most correlated columns
    return np.argsort(-np.abs(X[rows].T @ y[rows]))[:20]


def loo_accuracy(select_inside):
    everything = np.arange(60)
    hits = 0
    for i in everything:
        train = everything[everything != i]
        cols = pick(train if select_inside else everything)
        w = X[train][:, cols].T @ y[train]             # a tiny linear classifier
        hits += np.sign(X[i, cols] @ w) == y[i]
    return hits / 60


print(f"select on all rows: {loo_accuracy(False):.0%}")
print(f"select inside the split: {loo_accuracy(True):.0%}")
```

The program prints:

```text
select on all rows: 97%
select inside the split: 50%
```

The cross-validation loop was correct both times. The leak came before it: the held-out row had already voted on which features to keep. **Anything fitted to data belongs inside the split**: scalers, imputers, vocabularies, encoders, feature selection and threshold tuning.

Other ways the answer gets in:

- **Target leakage.** A column recorded after the outcome, such as `refund_issued` in a fraud model.
- **Time.** A random split of time-ordered data trains on the future.
- **Groups and duplicates.** The same patient, user or near-identical image in both splits.

Leakage shows up as a result that is too good. When a model beats your expectations, look at its most important feature first and ask when that value becomes known.
