# A pre-norm decoder block

Compute one pre-norm decoder block on `x` (`T × D`) with `n_heads` heads of width `d = D / n_heads`. `w` is a dict of
weights (nested lists): `g1`, `g2` (length `D`), `wq`, `wk`, `wv`, `wo` (`D × D`), `w_gate`, `w_up` (`D × F`),
`w_down` (`F × D`).

```
rms(z, g)  = z / sqrt(mean(z**2, last axis) + 1e-6) * g
h   = x + attention(rms(x, g1))           # causal multi-head attention, no positional encoding
out = h + (silu(n @ w_gate) * (n @ w_up)) @ w_down,  where n = rms(h, g2)
silu(z) = z / (1 + exp(-z))
```

`attention(n)`: `Q = n @ wq`, `K = n @ wk`, `V = n @ wv`, split into heads (`T × D → heads × T × d`, head `j` takes
columns `j·d .. (j+1)·d - 1`), causal scaled dot-product attention per head, merge back to `T × D`, then `@ wo`.

Return the `T × D` output.
