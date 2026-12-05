# Hints for Running p99 latency

## Hint 1

The answer after `n` values is the largest of the `r` smallest values, with `r = (p * n + 99) // 100`. What structure gives you "the largest of a set" in `O(1)`?

## Hint 2

Two heaps: `low` (a max-heap; store negated values with `heapq`) with the `r` smallest values, and `high` (a min-heap) with the rest. Every value in `low` is `<=` every value in `high`.

## Hint 3

Insert `x` into `low` if it is `<=` the top of `low`, otherwise into `high`. Then, while `len(low) > r`, move the top of `low` to `high`; while `len(low) < r`, move the top of `high` to `low`. Report `-low[0]`.
