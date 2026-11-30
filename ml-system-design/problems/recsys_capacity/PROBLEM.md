# Size the serving fleet for a feed

Write `solve(dau, requests_per_user, peak_factor, candidates, us_per_candidate, cores_per_server, utilization)`.

- `dau` daily active users each make `requests_per_user` feed requests a day; peak traffic is `peak_factor` times the
  daily average (a day has 86,400 seconds).
- Each request ranks `candidates` items at `us_per_candidate` microseconds of CPU each.
- Each server has `cores_per_server` cores, run at most at `utilization` (between 0 and 1).

Return `[peak_qps, servers]`: the peak requests per second (a float) and the smallest whole number of servers that
supplies the CPU needed at peak.

```
solve(100000000, 20, 2.5, 500, 20, 64, 0.5) -> [57870.37, 19]   (qps rounded)
```

Peak QPS is `10⁸ × 20 / 86400 × 2.5 ≈ 57,870`. CPU needed: `57,870 × 500 × 20 µs ≈ 578.7` core-seconds per second.
Each server gives `64 × 0.5 = 32`, so 578.7 / 32 = 18.1, which rounds up to 19 servers.

#### Follow-ups

- Which of these numbers would you push back on first to cut the fleet in half?
- How would a GPU ranker change the calculation?
