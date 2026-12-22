#### The idea
The perceptron is online: it looks at one sample at a time and updates only on a mistake. A mistake moves `w` toward
`y·x`, which raises that sample's margin by `‖x‖² + 1` (the `+1` is the bias). The order of samples matters, and a
zero margin counts as wrong, which is what gets the first update going from `w = 0`.

#### A solution
```python
import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    epochs: int,
) -> tuple[NDArray[np.float64], float, int]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    if not np.all((targets == 1) | (targets == -1)):
        raise ValueError("labels must be -1 or +1")
    w = np.zeros(features.shape[1])
    b = 0.0
    updates = 0
    for _ in range(epochs):
        for xi, yi in zip(features, targets):
            if yi * (xi @ w + b) <= 0:  # a zero margin is a mistake
                w += yi * xi
                b += yi
                updates += 1
    return w, b, updates
```

#### What it costs
`O(epochs·N·D)` time. On linearly separable data with margin `γ` and radius `R = max ‖x‖`, Novikoff's theorem bounds
the total number of mistakes by `(R/γ)²`, independent of `N`. On non-separable data it never settles, which is why
people use the averaged perceptron or move to a hinge loss (the SVM in the next exercise).

#### Pitfalls
- Using `< 0` instead of `<= 0`: from `w = 0` every margin is 0 and nothing is ever learned.
- Vectorising the epoch (updating with all mistakes at once): that is a different algorithm, batch gradient descent
  on the perceptron loss, and gives different numbers.
- Stopping early when an epoch is clean; the statement asks for every epoch (the result is the same, but the habit of
  reading the spec matters in an interview).
- Forgetting the bias update.

#### Follow-up answers

- **What does the perceptron convergence theorem say, and what does it need?** If the data is separable with margin `γ` and every `‖x‖ ≤ R`, the rule makes at most `(R / γ)²` mistakes in total. Without separability it never settles.
- **How is the perceptron different from logistic regression trained with SGD?** The perceptron updates only on mistakes, by a fixed amount. Logistic regression updates on every example in proportion to its error, so it keeps improving correct but uncertain points and gives probabilities.
- **How would you get a margin out of it?** Update whenever `y · score` is below a positive margin, or average the weights over all steps. The averaged version depends less on the last few examples and generalizes better.
