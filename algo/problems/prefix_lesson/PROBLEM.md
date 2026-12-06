# Lesson: prefix sums and difference arrays

A **prefix sum** array turns any range-sum question into two lookups. A **difference array** does the reverse: it
turns a range update into two writes. Together they are the cheapest tools in this course, and they show up inside many
others.

## Prefix sums

Define `P[0] = 0` and `P[i + 1] = P[i] + a[i]`. Then for any `l <= r`:

$$a_l + a_{l+1} + \dots + a_r = P_{r+1} - P_l.$$

The leading zero is a convention worth keeping: it removes every special case for ranges that start at index 0.

```python
from itertools import accumulate
P = list(accumulate(a, initial=0))        # len(a) + 1 entries
range_sum = P[r + 1] - P[l]
```

Building costs `O(n)`; each query costs `O(1)`. If values change between queries, use a Fenwick tree instead (range
data structures track).

## Counting ranges with a hash map

"How many ranges sum to exactly `k`?" A range `l..r` qualifies when `P[l] = P[r + 1] − k`. Walk left to right with a
dictionary counting the prefix values seen so far, starting with `{0: 1}`:

```python
seen, prefix, count = {0: 1}, 0, 0
for x in a:
    prefix += x
    count += seen.get(prefix - k, 0)
    seen[prefix] = seen.get(prefix, 0) + 1
```

This works with negative values, where a sliding window does not. Variants key the dictionary by `prefix % m`
(ranges divisible by `m`) or store the first index of each prefix (longest such range).

## Difference arrays

To add `v` to every element of `a[l..r]` many times, store only the changes: `D[l] += v` and `D[r + 1] −= v`. After all
updates, one prefix sum over `D` gives the final array. Each update is `O(1)` however long the range is.

## Two dimensions

`S[i][j]`, the sum of the rectangle above and to the left of `(i, j)`, is built and queried with
**inclusion-exclusion**: add two overlapping regions, subtract their overlap. Any rectangle is four lookups. A 2D
difference array applies a rectangle update with four writes.

## In ML systems

Tokens processed between two steps, cumulative FLOPs for a learning-rate schedule, GPU reservations per day, the sum of
an attention map over a block of positions, and integral images in classical computer vision (the Viola-Jones detector
evaluates its features with exactly this trick).

## Exercises in this track

[Tokens processed between two steps](#/gym/algo/range_token_sums),
[Runs of steps with a given net loss change](#/gym/algo/runs_with_net_change),
[Daily GPU usage from reservations](#/gym/algo/gpu_reservations) and
[Rectangle sums over an attention heatmap](#/gym/algo/heatmap_sums).

## Further reading

- CP-Algorithms, [Fenwick tree](https://cp-algorithms.com/data_structures/fenwick.html), for prefix sums that change.
- Viola and Jones, [Rapid Object Detection using a Boosted Cascade of Simple Features](https://doi.org/10.1109/CVPR.2001.990517)
  (2001), the "integral image": 2D prefix sums in practice.
- Python's [`itertools.accumulate`](https://docs.python.org/3/library/itertools.html#itertools.accumulate) and NumPy's
  `cumsum`, the vectorized form of a prefix sum.
