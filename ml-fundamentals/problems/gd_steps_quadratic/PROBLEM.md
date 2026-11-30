# Steps to converge, with and without momentum

Minimize the diagonal quadratic `L(w) = 0.5 · Σ diag[i] · w[i]²` (minimum at 0) with heavy-ball momentum:

```
v = mu * v + grad(w);   w = w - lr * v          # v starts at 0; mu = 0 is plain gradient descent
```

Starting from `w0`, return the number of steps until `max(|w[i]|) < tol`, or `-1` if that has not happened after
`max_steps` steps. If `w0` already satisfies it, return 0.
