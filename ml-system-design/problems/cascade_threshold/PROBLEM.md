# Pick a cascade threshold

A small model answers every query first and reports a confidence. If the confidence is **below** a threshold `t`, the
query is escalated to a large model and the large model's answer is used. Write
`solve(conf, small_ok, large_ok, thresholds, small_cost, large_cost, target)`.

- `conf[i]`: the small model's confidence on labelled query `i`; `small_ok[i]`, `large_ok[i]`: whether each model's
  answer to it is correct (booleans).
- Cost per query: `small_cost` always, plus `large_cost` if escalated.
- For each candidate `t` in `thresholds`, compute the accuracy (share of correct final answers) and the mean cost.

Return `[t, accuracy, cost]` for the candidate with the lowest cost among those with `accuracy ≥ target` (ties: the
higher accuracy, then the smaller `t`). If none meets the target, return `None`.

```
conf = [0.9, 0.8, 0.4, 0.3]; small_ok = [True, True, False, True]; large_ok = [True, True, True, False]
solve(conf, small_ok, large_ok, [0.0, 0.5, 1.1], 1.0, 10.0, 0.75) -> [0.0, 0.75, 1.0]
solve(conf, small_ok, large_ok, [0.0, 0.5, 1.1], 1.0, 10.0, 1.0) -> None
```

With `t = 0.5` the two low-confidence queries go to the large model: one is fixed, one is broken, so accuracy stays at
0.75 for a cost of 6. Escalation only pays when the large model is right where the small one is wrong.

#### Follow-ups

- Why should the threshold be chosen on a held-out set and re-checked when traffic changes?
- What if the small model's confidence is badly calibrated? What would you train instead?
