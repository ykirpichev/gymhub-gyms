## Hint 1

Build the buckets first, then walk them in order with a clock `t`: `start = max(t, max(ready_ms[i] for i in bucket))`, `t = start + size / mb_per_ms`.

## Hint 2

The last gradient is ready at `max(ready_ms)`.
