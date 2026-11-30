# Pace a daily budget

Write `solve(budget, forecast, actual)` that simulates a campaign's day under a throttling pacer.

- `forecast[h]`: the spend the campaign would make in hour `h` if it entered every auction, as predicted at the start
  of the day. `actual[h]`: what it really would have spent in hour `h` at full participation. Both have `H` entries.
- At the start of each hour, with `remaining` budget and `rest = sum(forecast[h:])`, the pacer sets the participation
  rate `p = min(1, remaining / rest)` (or `p = 1` if `rest` is 0).
- The hour's spend is `min(remaining, p * actual[h])`, and `remaining` decreases by it.

Return `[spends, remaining]`: the list of `H` hourly spends and the budget left at the end of the day.

```
solve(100, [50, 50, 50, 50], [50, 50, 50, 50]) -> [[25.0, 25.0, 25.0, 25.0], 0.0]
solve(100, [50, 50, 50, 50], [100, 100, 100, 100]) -> [[50.0, 33.33, 16.67, 0.0], 0.0]   (rounded)
```

The second day has twice the forecast traffic. The pacer re-plans every hour, but it keeps trusting the forecast for
the hours ahead, so half the budget goes in the first hour and nothing is left for the last one. The follow-ups ask
you to fix that.

#### Follow-ups

- Change the controller so it also learns from the error between forecast and actual spend so far.
- Throttling or bid shading: which do you prefer for a small advertiser, and why?
