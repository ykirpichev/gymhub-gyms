# Read a launch experiment

Write `solve(n_c, conv_c, n_t, conv_t, err_c, err_t)` that reads a 50/50 experiment the way a launch review would.
`n_*` are users per arm, `conv_*` users who converted (the primary metric), `err_*` users who hit an error (a
guardrail).

1. **Sample ratio**: `chi2 = Σ (n − e)² / e` over both arms with `e = (n_c + n_t) / 2`. If `chi2 > 10.83`
   (p < 0.001), return `["invalid", 0.0]`.
2. **Guardrail**: one-sided pooled two-proportion z-test on errors (treatment minus control). If `z > 1.645`, return
   `["guardrail", lift]`.
3. **Primary**: two-sided pooled two-proportion z-test on conversion. With `lift = p_t / p_c − 1` (0.0 if `p_c` is 0):
   `z ≥ 1.96` gives `["launch", lift]`, `z ≤ −1.96` gives `["worse", lift]`, otherwise `["flat", lift]`.

A pooled z-test with pooled rate 0 or 1 has `z = 0`.

```
solve(50000, 5000, 50000, 5300, 500, 520) -> ["launch", 0.06]
```

#### Follow-ups

- The verdict is "launch" but the lift is 0.4% and the confidence interval spans 0.1% to 0.7%. Is it worth the
  added complexity?
- Why are the checks in this order?
