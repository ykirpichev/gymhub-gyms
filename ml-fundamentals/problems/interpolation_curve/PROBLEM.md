# Draw the double descent curve

Reproduce double descent with a model whose size you can turn like a knob: random ReLU features followed by a linear layer.

`V` is a fixed random matrix of shape `inputs × max width`. A model of width `k` has the features `relu(X @ V[:, :k]) / sqrt(k)` and fits only the linear weights `w` on them, without an intercept:

- `ridge == 0`: the least-squares solution of minimum norm.
- `ridge > 0`: the minimizer of `‖F w − y‖² + ridge·‖w‖²`.

Return `[train_errors, test_errors, worst]`: the mean squared errors for each width in `widths`, and the width with the largest test error. Widths can be smaller or larger than the number of training rows.
