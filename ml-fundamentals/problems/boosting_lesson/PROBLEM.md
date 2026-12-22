# Boosting is gradient descent on predictions

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
y = np.array([0, 0, 1, 0, 1, 1])
score = np.zeros(6)                                    # log-odds, the ensemble so far

for round_ in range(3):
    p = 1 / (1 + np.exp(-score))
    g, h = p - y, p * (1 - p)                          # derivatives of the log loss
    left = x < 2.5                                     # one fixed split, for clarity
    for side in (left, ~left):
        leaf = -g[side].sum() / (h[side].sum() + 1.0)  # lambda = 1
        score[side] += 0.5 * leaf                      # learning rate 0.5
    print(round_, "loss", np.mean(np.logaddexp(0, score) - y * score).round(4))
```

The program prints:

```text
0 loss 0.6057
1 loss 0.549
2 loss 0.5108
```

Gradient boosting adds one small tree at a time. The tree is fitted to the negative gradient of the loss at the current predictions: for squared error that is the residual `y − F`, for log loss `y − p`. A bagged forest reduces variance; boosting reduces **bias**, and too many rounds overfit. Choose the number of rounds by early stopping on validation data.

XGBoost also uses the second derivative. With `G` and `H` the sums of gradients and hessians in a leaf:

| Quantity | Formula |
|---|---|
| leaf weight | `−G / (H + λ)` |
| leaf score | `G² / (H + λ)` |
| gain of a split | `½ (score_left + score_right − score_parent) − γ` |

`λ` shrinks leaves with little evidence, and `γ` is the gain a split must beat. Libraries first put each feature into at most 256 bins, so a split search looks at bins instead of rows.

On tables with mixed columns, gradient-boosted trees are still the baseline to beat.
