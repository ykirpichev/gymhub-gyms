# Newton's method on logistic regression

```python
import numpy as np

x = np.array([-2.0, -1.0, 0.5, 1.0, 2.0, 3.0])
y = np.array([0, 0, 1, 0, 1, 1])

w = 0.0
for step in range(6):
    p = 1 / (1 + np.exp(-w * x))
    gradient = np.sum((p - y) * x) + 0.1 * w            # 0.1 is the L2 penalty
    curvature = np.sum(p * (1 - p) * x * x) + 0.1
    w -= gradient / curvature
    print(step, round(w, 6))
```

The program prints:

```text
0 0.763359
1 1.062004
2 1.146451
3 1.15192
4 1.151941
5 1.151941
```

Gradient descent needs a learning rate and hundreds of steps. Newton's method divides by the curvature instead, and near the solution the number of correct digits roughly doubles each step. With `d` features the curvature is the matrix `XᵀWX`, where `W` holds `p(1 − p)`, and each step solves a `d × d` system: cheap for hundreds of features, impossible for millions.

Two things break it:

- **Separable data.** If a line separates the classes perfectly, larger weights always lower the loss and the minimum is at infinity. An L2 penalty makes it finite.
- **Steps that overshoot.** Far from the solution `p(1 − p)` is nearly 0 and the step is huge. Halve the step until the loss goes down.
