# Backpropagate through causal attention

Implement the forward and backward pass of multi-head causal self-attention for one sequence, without an autograd library.

Write `solve(x, wq, wk, wv, wo, n_heads, grad_out)`. `x` is `T × D`, each weight is `D × D`, and `D` is divisible by `n_heads`. With `d = D / n_heads`:

```
Q, K, V = x @ wq, x @ wk, x @ wv            # each split into heads: H × T × d
S = Q @ Kᵀ / sqrt(d)                        # H × T × T, position i may use j <= i only
P = softmax(S) over the allowed positions
out = merge_heads(P @ V) @ wo               # T × D
```

Head `h` takes columns `h*d` to `(h+1)*d - 1` of `Q`, `K` and `V`, and merging puts them back.

`grad_out` (`T × D`) is the gradient of a scalar loss with respect to `out`. Return `(out, grads)`, where `grads` is a dict with the keys `"x"`, `"wq"`, `"wk"`, `"wv"` and `"wo"`. Each gradient has the shape of its variable.

Scores can be in the thousands. Every returned value must be finite.

```
solve([[1., 0.], [0., 1.]], I, I, I, I, 1, [[1., 0.], [0., 1.]])       # I is the 2 × 2 identity
-> out         = [[1., 0.], [0.3302, 0.6698]]
   grads["wv"] = [[1., 0.3302], [0., 0.6698]]
   grads["wq"] = [[0., 0.], [-0.1564, 0.1564]]
```

**Follow-ups** (answered in the worked solution)

- Which arrays from the forward pass does the backward pass need? How large are they at `T = 32,768`?
- What happens to the gradient of `wq` when one score is far above the others?
