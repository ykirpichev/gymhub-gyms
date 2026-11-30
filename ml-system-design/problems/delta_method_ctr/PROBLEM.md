# Variance of a ratio metric

Write `solve(clicks, views)`. Both are lists of `n ≥ 2` per-user totals for one experiment arm (every user has at
least one view). Return `[ctr, se]`:

- `ctr = sum(clicks) / sum(views)`;
- `se` the delta-method standard error of `ctr`, using sample variances and covariance (dividing by `n − 1`) of the
  per-user values `C` and `V`, with means `μC`, `μV`:

```
var = (1/n) * ( var(C)/μV² − 2 μC cov(C, V)/μV³ + μC² var(V)/μV⁴ )
se  = sqrt(var)
```

```
solve([1, 1], [10, 10]) -> [0.1, 0.0]
```

#### What interviewers look for

- Recognising that views of one user are not independent, so the naive binomial variance `p(1 − p)/total_views` is
  wrong when the randomisation unit is the user.
- Knowing the bootstrap over users is the general fallback.

#### Follow-ups

- Compare this standard error with the naive `sqrt(p (1 − p) / sum(views))` on a heavy-user sample. Which is larger,
  and why?
- How would you get a confidence interval for the relative lift between two arms?
