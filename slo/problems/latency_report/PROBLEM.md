# Percentiles and goodput

Given the latencies of a batch of requests in milliseconds (`None` for a request that never got an answer), a list of
percentiles `ps` and a deadline `deadline_ms`, return `[percentiles, goodput]`:

- `percentiles`: for each `p` in `ps`, the **nearest-rank** percentile of the answered requests: sort them and take the
  value at position `ceil(p / 100 × n)`, counting from 1 (position 1 when that is 0). Use `None` for every percentile when
  no request was answered.
- `goodput`: the fraction of **all** requests (answered or not) whose latency is at most `deadline_ms`, or `0.0` for an
  empty batch.

Example: `solve([12, 7, None, 30, 9], [50, 99], 20)` → `[[9, 30], 0.6]`. The four answered latencies sorted are
`7, 9, 12, 30`; the p50 is at position 2 and the p99 at position 4; three of the five requests finished within 20 ms.
