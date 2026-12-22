# Bias and variance are measurable

```python
import numpy as np

rng = np.random.default_rng(0)
grid = np.linspace(-1, 1, 50)
truth = np.sin(3 * grid)

for degree in (1, 7):
    runs = []
    for _ in range(300):                                 # 300 independent training sets
        x = rng.uniform(-1, 1, 40)
        y = np.sin(3 * x) + rng.normal(0, 0.3, 40)
        runs.append(np.polyval(np.polyfit(x, y, degree), grid))
    runs = np.array(runs)
    near = np.abs(grid) < 0.8                            # skip the edges, where polynomials blow up
    bias2 = np.mean((runs.mean(axis=0) - truth)[near] ** 2)
    variance = np.mean(runs.var(axis=0)[near])
    print(f"degree {degree}: bias^2 {bias2:.3f}  variance {variance:.3f}")
```

The program prints:

```text
degree 1: bias^2 0.124  variance 0.013
degree 7: bias^2 0.000  variance 0.017
```

For squared error, expected test error = bias² + variance + noise. **Bias** is what remains when you average over training sets: a line can't bend. **Variance** is how much the fit changes when the training set changes.

In practice you have one training set, so read the errors instead:

| Training error | Validation error | Problem | What helps |
|---|---|---|---|
| high | about as high | bias | better features, a richer model, less regularization, longer training |
| low | much higher | variance | more data, regularization, a simpler model, averaging models |

**Regularization** accepts some bias to remove more variance. L2 (`λ‖w‖²`) shrinks every weight, L1 (`λ‖w‖₁`) sets some exactly to zero, and dropout, augmentation and early stopping do the job in networks. More data lowers variance but not bias, so a model whose two errors have already met won't improve with more rows.
