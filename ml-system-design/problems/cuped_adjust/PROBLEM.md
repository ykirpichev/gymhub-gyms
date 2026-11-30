# Reduce variance with CUPED

Write `solve(x_control, y_control, x_treat, y_treat)`. For each user, `x` is the metric in the weeks before the
experiment and `y` the metric during it.

1. Pool both arms. Compute `θ = cov(x, y) / var(x)` over all users (population formulas, dividing by `n`). If
   `var(x)` is 0, use `θ = 0`.
2. Adjust every user: `y' = y − θ (x − mean(x))`, with the pooled mean of `x`.
3. Return `[raw_effect, cuped_effect, reduction]`:
   - `raw_effect = mean(y_treat) − mean(y_control)`;
   - `cuped_effect` the same with `y'`;
   - `reduction = 1 − var(y') / var(y)` over all users pooled (0 if `var(y)` is 0).

```
solve([1, 2, 3], [2, 3, 4], [1, 2, 3], [3, 4, 5]) -> [1.0, 1.0, 0.7273]   (rounded)
```

Here `y` is exactly `x + 1` plus the treatment effect, so the adjustment removes all the between-user spread; the
pooled variance that is left comes from the effect itself (treatment values sit 1 higher).

#### What interviewers look for

- Why it is unbiased: `x` is measured before assignment, so it cannot be affected by the treatment.
- The variance shrinks by about `1 − ρ²`, which converts directly into fewer users or days.
- What to do for users with no pre-period data.

#### Follow-ups

- Could you use a covariate measured during the experiment, such as session count? Why not?
- How would you use several covariates, or a model's prediction, as `x`?
