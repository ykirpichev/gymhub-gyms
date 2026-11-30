# One DDIM step

Take one deterministic DDIM step from noise level `abar_t` to the earlier (less noisy) level `abar_prev`. Given the
current sample `x_t` and the network's noise prediction `eps_hat` (lists of the same length):

```
x0_hat = (x_t − sqrt(1 − abar_t) · eps_hat) / sqrt(abar_t)
x_prev = sqrt(abar_prev) · x0_hat + sqrt(1 − abar_prev) · eps_hat
```

Return `[x_prev, x0_hat]`.
