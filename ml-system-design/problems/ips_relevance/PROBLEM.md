# Unbiased relevance from biased clicks

Write `solve(logs, propensity, n_items, clip)`.

- `logs`: a list of impressions `[item, position, clicked]`, with `item` in `0 .. n_items-1`, `position` a 0-based
  slot and `clicked` 0 or 1.
- `propensity[p]`: the probability that a user examines slot `p`.
- `clip`: a lower bound for propensities, in `(0, 1]`.

For each item, return the mean over its impressions of `clicked / max(propensity[position], clip)`. An item with no
impressions gets `0.0`. Return a list of `n_items` floats.

```
propensity = [1.0, 0.5, 0.25]
logs = [[0, 0, 1], [0, 0, 0], [1, 2, 1], [1, 2, 0], [1, 2, 0], [1, 2, 0]]
solve(logs, propensity, 3, 0.1) -> [0.5, 1.0, 0.0]
```

Item 0 has a raw click rate of 0.5 in the top slot. Item 1 has a raw rate of 0.25, but it was always in a slot that
is examined a quarter of the time, so its estimated relevance is 1.0: it is clicked whenever it is seen.

#### Follow-ups

- How would you estimate the propensities in the first place?
- The estimate for an item shown only in slot 30 is huge and noisy. What does clipping do to it, and what is the cost?
