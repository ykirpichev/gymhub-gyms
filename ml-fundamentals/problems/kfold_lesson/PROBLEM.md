# Cross-validation has an error bar

```python
import numpy as np

patients = ["ana", "ana", "ben", "ben", "ben", "cy", "dee", "dee"]
fold_of = {"ben": 0, "ana": 1, "dee": 2, "cy": 2}       # a patient is in one fold only
folds = np.array([fold_of[p] for p in patients])
y = np.array([3.0, 3.2, 5.0, 5.1, 4.9, 2.0, 4.0, 4.2])

errors = []
for k in range(3):
    held = folds == k
    prediction = y[~held].mean()                        # the simplest model: a constant
    errors.append(np.mean((y[held] - prediction) ** 2))

errors = np.array(errors)
standard_error = errors.std(ddof=1) / np.sqrt(len(errors))
print(f"{errors.mean():.2f} +/- {standard_error:.2f}")
```

The program prints `1.96 +/- 0.52`.

With one validation split, the winner may be lucky. K-fold cross-validation trains `K` times, each time holding out a different fold, and averages. The spread of the fold errors shows how much of a difference to believe.

If the same patient appears on both sides of the split, the model can recognize the patient instead of learning the task. Assign **groups** to folds, never rows. For time series, train on the past and validate on the future.

> [!NOTE]
> The **one-standard-error rule**: among models whose mean error is within one standard error of the best, take the simplest. It gives up a difference you couldn't have measured anyway.
