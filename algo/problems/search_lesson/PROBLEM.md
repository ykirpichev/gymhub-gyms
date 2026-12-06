# Lesson: binary search on the answer

Binary search is not only for finding a value in a sorted array. It finds the boundary of **any monotone yes/no
question**. If "can we do it with capacity `C`?" is false up to some point and true from then on, you can find that
point with `O(log range)` questions, even when there is no array at all.

## Monotone predicates

Write the question as a function `ok(x)` that is `False, False, …, False, True, True, …`. Binary search keeps an
interval `[lo, hi]` with the invariant "`ok(lo − 1)` is false and `ok(hi)` is true" and halves it until it has one
candidate.

```python
def first_true(lo, hi, ok):          # smallest x in [lo, hi] with ok(x); ok(hi) must be True
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid                  # mid works: the answer is mid or smaller
        else:
            lo = mid + 1              # mid fails: the answer is larger
    return lo
```

Write this once, the same way every time. Off-by-one bugs in binary search come from mixing conventions
(`hi` inclusive or exclusive, `mid` rounding down or up) mid-function.

## Searching a sorted array

The plain case first. On a sorted array, two searches answer every "where does `x` go?" question:

- **lower bound**, the first index with `a[i] >= x` (`bisect.bisect_left`);
- **upper bound**, the first index with `a[i] > x` (`bisect.bisect_right`).

Both are `first_true` with `ok(i) = a[i] >= x` or `a[i] > x`. The elements equal to `x` sit between them, so
`upper_bound(hi) − lower_bound(lo)` counts the elements in `[lo, hi]`, and `lower_bound(x)` is where `x` would be
inserted to keep the array sorted.

## Search on the answer

"Split these layers into `k` contiguous pipeline stages so that the slowest stage is as fast as possible" is hard to
optimize directly. Flip it into a decision problem: "can we split into at most `k` stages with no stage above `T`?"
That has a greedy check in `O(n)`: fill each stage until adding the next layer would exceed `T`. It is monotone (a
bigger `T` never hurts), so binary search `T` between `max(layer)` and `sum(layers)`.

| Optimization question                          | Decision question (monotone)               |
| ---------------------------------------------- | ------------------------------------------ |
| smallest daily capacity to ship in `D` days    | can capacity `C` ship in `D` days?         |
| smallest max stage time with `k` stages        | can `k` stages each stay under `T`?        |
| largest batch that fits in memory              | does batch `b` fit?                        |

Total cost: `O(check · log range)`. With integer answers the range is the gap between the obvious lower and upper
bound; with real answers, iterate a fixed number of times or until the gap is below a tolerance.

## Divide and conquer, briefly

Binary search is divide and conquer that throws away one half. When both halves matter (merge sort, the inversion
count), you get `T(n) = 2T(n/2) + O(n)`. When one half is discarded, `T(n) = T(n/2) + O(1) = O(log n)`.

## In ML systems

Pipeline-parallel stage balancing, the largest batch size or sequence length that fits a memory budget, the learning
rate at which training first diverges (a coarse search over a monotone-ish signal), and capacity planning
("the fewest replicas that keep p99 under the SLO").

## Exercises in this track

[Count log lines in a time range](#/gym/algo/count_in_range),
[Count inversions](#/gym/algo/count_inversions) (in the sweeping track, the divide-and-conquer twin),
[Minimum shipping capacity](#/gym/algo/ship_capacity) and [Balance pipeline stages](#/gym/algo/pipeline_stages).

## Further reading

- CP-Algorithms, [Binary search](https://cp-algorithms.com/num_methods/binary_search.html), including search on
  the answer and on real numbers.
- Python's [`bisect`](https://docs.python.org/3/library/bisect.html) module, and its `key=` argument (Python 3.10+)
  for searching a monotone function of a sorted list.
- Jeff Erickson, *Algorithms*, chapter 1 (recursion and divide and conquer):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
