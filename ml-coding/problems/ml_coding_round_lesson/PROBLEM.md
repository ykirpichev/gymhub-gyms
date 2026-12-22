# How an ML coding round works

You get 30 to 45 minutes, Python and NumPy, and a model or metric to write from its definition. A solution can be right on the example and still fail on numbers the interviewer has ready. This program shows the two failures that come up most.

```python
import numpy as np

# 1. The loss of a confident mistake
scores = np.array([1000.0, -1000.0])  # the correct class is 1
shifted = scores - scores.max()
p = np.exp(shifted) / np.exp(shifted).sum()
with np.errstate(divide="ignore"):
    print("log of the probability:", -np.log(p[1]))
print("from the scores:", np.log(np.exp(shifted).sum()) - shifted[1])

# 2. A silent broadcast
prediction = np.array([[1.0], [2.0], [3.0]])  # N x 1
target = np.array([1.0, 2.0, 3.0])            # N
error = prediction - target
print("error shape:", error.shape, "MSE:", round((error**2).mean(), 3))
```

The program prints:

```text
log of the probability: inf
from the scores: 2000.0
error shape: (3, 3) MSE: 1.333
```

The probability of class 1 rounded to 0, and its logarithm is lost. Computed from the shifted scores, the loss is exact. In the second part every prediction is perfect, yet the MSE is 1.333, because `N × 1` minus `N` compares every prediction with every target.

#### A routine that works under time pressure

1. **Say the shapes.** "`X` is `N × D`, `y` is `N`, I return `D` weights and a bias." Ask about ties, empty input and label types.
2. **Write the formulas as a comment**: prediction, loss, gradient.
3. **Write the shortest correct version.** Use matrix products where they are natural.
4. **Run one example you can check by hand**, then one edge case: a single row, a constant column, an empty cluster.
5. **State the cost**, and what you would change for 100 times the data.

Three habits prevent most failures. Compute log probabilities from logits, not from probabilities. Update all parameters from the same predictions. Never let test data influence anything you fit.

#### The exercises

Each statement fixes the details that would make results differ, such as tie rules and factors of 2. The tests check them. Hints open one at a time, and the worked solution also answers the follow-up questions an interviewer would ask next.
