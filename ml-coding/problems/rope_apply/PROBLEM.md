# Rotary position embeddings

Apply RoPE to `x`, a list of `T` vectors of even width `d` (one head), where vector `t` sits at position
`positions[t]`. For each pair `i = 0 .. d/2 - 1`, with `theta_i = base ** (-2 * i / d)` and `a = position * theta_i`:

```
out[2i]   = x[2i] * cos(a) - x[2i+1] * sin(a)
out[2i+1] = x[2i] * sin(a) + x[2i+1] * cos(a)
```

Return the `T × d` result.
