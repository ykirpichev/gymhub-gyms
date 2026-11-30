# A token-bucket rate limiter

Write `solve(rate, capacity, requests)` for one tenant's token-bucket limiter.

- The bucket holds up to `capacity` tokens and starts **full** at time 0. It refills continuously at `rate` tokens
  per second, never above `capacity`.
- `requests`: a list of `[time, cost]`, sorted by time (seconds, `time ≥ 0`). A request is **admitted** if the bucket
  holds at least `cost` tokens at that moment, which are then removed; otherwise it is rejected and nothing is removed.

Return a list of booleans, one per request.

```
solve(1.0, 5.0, [[0, 3], [0, 3], [2, 3], [10, 5]]) -> [True, False, True, True]
```

After the first request 2 tokens are left, too few for the second. Two seconds later there are 4, enough for the
third. By time 10 the bucket is full again.

#### Follow-ups

- For an LLM API, should the cost be requests, prompt tokens, or output tokens? Output tokens are unknown when the
  request arrives: what do you do?
- How would you run this limiter across 50 gateway instances?
