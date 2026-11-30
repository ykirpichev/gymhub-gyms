# Canary or rollback

Write `solve(base_errors, base_n, canary_errors, canary_n, min_n, z_crit)` that turns a canary's numbers into a
decision.

- If `canary_n < min_n`, return `"wait"`.
- Otherwise compute the pooled error rate `p = (base_errors + canary_errors) / (base_n + canary_n)`. If `p` is 0 or 1,
  return `"promote"`.
- Compute `z = (p_c − p_b) / sqrt(p (1 − p) (1/base_n + 1/canary_n))` with `p_b`, `p_c` each arm's error rate. Return
  `"rollback"` if `z > z_crit` (the canary is significantly worse), else `"promote"`.

```
solve(100, 10000, 30, 1000, 500, 2.33) -> "rollback"
```

The canary's error rate is 3% against 1% for the baseline; `z ≈ 5.6`.

#### Follow-ups

- Which metrics besides errors would you gate a model canary on?
- Why is a one-sided test appropriate here, and what does `min_n` protect against?
