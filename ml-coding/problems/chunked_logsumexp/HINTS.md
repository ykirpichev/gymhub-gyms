## Hint 1

First make a stable reduction for one chunk. What can you subtract before exponentiating?

## Hint 2

If the log totals are `a` and `b`, the merged total in log space is `log(exp(a) + exp(b))`.

## Hint 3

Use `np.logaddexp` on two log totals. The empty sum has log value `-inf`.
