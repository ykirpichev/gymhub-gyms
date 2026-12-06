## Hint 1

The Jacobian of softmax is $\mathrm{diag}(s) - s s^\top$. Multiply it by `g` symbolically before writing any code.

## Hint 2

`(g * s).sum(axis=1, keepdims=True)` is the per-row dot product, shaped to broadcast.
