# A score, and a loss that judges it

```python
import numpy as np

area = np.array([30.0, 45.0, 60.0, 80.0])
rent = np.array([610.0, 790.0, 1010.0, 1290.0])
X = np.column_stack([area, np.ones(4)])                 # the last column is the intercept

w, b = np.linalg.lstsq(X, rent, rcond=None)[0]
residual = rent - X @ [w, b]
print(f"rent = {w:.2f} * area + {b:.0f}")
assert np.allclose(X.T @ residual, 0)                   # the condition that defines the minimum

logit = np.array([-3.0, 0.0, 3.0])
p = 1 / (1 + np.exp(-logit))
print("p =", p.round(3), " loss if y = 1:", (-np.log(p)).round(3))
```

The program prints:

```text
rent = 13.72 * area + 188
p = [0.047 0.5   0.953]  loss if y = 1: [3.049 0.693 0.049]
```

A linear model computes `z = w·x + b`. What you do with `z` depends on the task:

| Task | Prediction | Loss |
|---|---|---|
| a number | `z` | squared error; Huber if some targets are wildly wrong |
| yes or no | `sigmoid(z)`, a probability | binary cross-entropy |
| one of K classes | softmax of K scores | cross-entropy |
| any subset of K tags | a sigmoid per tag | binary cross-entropy per tag |
| a margin between two classes | the sign of `z` | hinge, `max(0, 1 − y z)` with `y = ±1` (the SVM) |

"Linear" means linear in the weights. Adding `area²` as a column still gives a least-squares problem with a closed form.

For cross-entropy the gradient with respect to the score is `p − y`: prediction minus target. Squared error on `p` would multiply that by `p(1 − p)`, which is almost zero exactly when the model is confidently wrong. That is why classifiers don't train on squared error.

> [!TIP]
> Never compute `log(sigmoid(z))` in two steps: at `z = −800` it is `log(0)`. `np.logaddexp(0, -z)` is the same loss for `y = 1`, stable for every `z`.
