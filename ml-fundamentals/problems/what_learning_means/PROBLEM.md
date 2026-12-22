# Fit three models, trust one number

```python
import numpy as np

rng = np.random.default_rng(3)


def sample(n):
    x = rng.uniform(-1, 1, n)
    return x, np.sin(3 * x) + rng.normal(0, 0.2, n)


def mse(coef, data):
    x, y = data
    return float(np.mean((np.polyval(coef, x) - y) ** 2))


train, val, test = sample(20), sample(200), sample(200)
fits = {d: np.polyfit(*train, d) for d in (1, 3, 9)}
for d, coef in fits.items():
    print(f"degree {d}: train {mse(coef, train):.3f}  val {mse(coef, val):.3f}")

best = min(fits, key=lambda d: mse(fits[d], val))
print(f"chosen degree {best}, test {mse(fits[best], test):.3f}")
```

The program prints:

```text
degree 1: train 0.188  val 0.186
degree 3: train 0.047  val 0.045
degree 9: train 0.028  val 2.937
chosen degree 3, test 0.053
```

Learning here means choosing the coefficients with the smallest average **loss** on the training rows. The noise has variance 0.04, so no model can expect a test error below 0.04. Degree 9 gets below that on its own training rows: it has fitted the noise.

Three sets, three jobs: training rows fit the parameters, validation rows choose between models, and test rows estimate the error of the final choice. Once a score has influenced a choice, it is no longer an unbiased estimate, which is why the test set is used once.

| Labels | Name | Example |
|---|---|---|
| a number for every row | regression | delivery time |
| a category for every row | classification | fraud or not |
| none | clustering, density or projection | customer segments |
| for a few rows only | semi-supervised | 5,000 coded charts, 45,000 uncoded |

Change the training size from 20 to 200 and run it again: degree 9 stops being a problem. Overfitting is a relation between the model and the amount of data, not a property of the model.
