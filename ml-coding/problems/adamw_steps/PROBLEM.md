# AdamW, step by step

Run AdamW on a parameter vector for several steps.

- `w`: the initial parameters, a list of floats.
- `grads`: a list of gradient vectors, one per step (already computed; they do not depend on `w`).
- `lr`, `b1`, `b2`, `eps`, `wd`: the hyperparameters.

At step `t = 1, 2, …`:

```
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat = m / (1 - b1 ** t)
v_hat = v / (1 - b2 ** t)
w = w - lr * (m_hat / (sqrt(v_hat) + eps) + wd * w)
```

`m` and `v` start at zero, and the decay term uses the parameters from before the step. Return the final parameters
as a list.
