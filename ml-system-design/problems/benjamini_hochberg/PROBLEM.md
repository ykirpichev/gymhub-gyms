# Control the false discovery rate

Write `solve(pvalues, alpha)` that applies the **Benjamini–Hochberg** procedure and returns the sorted list of indices
of the hypotheses it rejects.

Sort the `m` p-values ascending, `p(1) ≤ … ≤ p(m)`. Find the largest `k` with `p(k) ≤ k · alpha / m`. Reject the
hypotheses with the `k` smallest p-values (all of them, even ones above their own threshold). If there is no such `k`,
reject none. Break ties in sorting by lower index.

```
solve([0.01, 0.04, 0.03, 0.045], 0.05) -> [0, 1, 2, 3]
```

Thresholds for `k = 1..4` are `0.0125, 0.025, 0.0375, 0.05`, and the sorted p-values are `0.01, 0.03, 0.04, 0.045`.
`k = 2` and `k = 3` fail, but `k = 4` passes (`0.045 ≤ 0.05`), and the procedure takes the **largest** `k` that
passes, so all four are rejected.

#### Follow-ups

- How does this differ from Bonferroni, and when would you still use Bonferroni?
- An experiment reports 40 metrics and 3 are significant at 0.05. What do you tell the product manager?
