# Lesson: two pointers and sliding windows

Many array problems ask about **pairs** of positions or about **contiguous ranges**. Checking every pair or every range
is `O(n²)`. Two pointers bring that down to `O(n)` when one fact holds: as one index moves forward, the best position
for the other index never moves back. Then both indices sweep the array once, and the total work is at most `2n` steps.

## Pointers that move toward each other

On a **sorted** array, put `lo` at the start and `hi` at the end. Compare `a[lo] + a[hi]` with a target and move the
pointer that cannot be part of any further answer:

```python
lo, hi = 0, len(a) - 1
while lo < hi:
    if a[lo] + a[hi] <= budget:
        # a[lo] works with every element in lo+1..hi
        lo += 1
    else:
        # a[hi] is too big for every remaining partner
        hi -= 1
```

Each comparison eliminates one element for good. Sorting is what makes that safe.

## Windows that grow and shrink

A window `[l, r]` over a sequence keeps a summary of its contents: a sum, a count per value, the number of
requirements still missing. Move `r` forward to grow it and `l` forward to shrink it, updating the summary in `O(1)`.
Two templates cover most problems:

| Goal                                   | Loop                                                         |
| -------------------------------------- | ------------------------------------------------------------ |
| **longest** window that is valid       | grow `r`; **while invalid**, shrink `l`; record `r − l + 1`    |
| **shortest** window that is valid      | grow `r`; **while valid**, record `r − l + 1` and shrink `l`   |

```python
def longest_valid(seq):
    l = best = 0
    for r, x in enumerate(seq):
        add(x)
        while not valid():
            remove(seq[l]); l += 1
        best = max(best, r - l + 1)
    return best
```

## When a window is not enough

The templates need a **monotone** condition: shrinking a valid window keeps it valid (for "longest"), or growing a valid
window keeps it valid (for "shortest"). "At most `k` distinct values" and "sum at least `T` with positive values" are
monotone. "Sum exactly `k` with negative values" is not: removing a negative value raises the sum. That case needs
prefix sums and a hash map, the next track.

## Fixed-size windows

When the window length is fixed at `k`, add `seq[r]` and remove `seq[r − k]` on each step. The deque of the monotonic
stacks track is the same idea with a summary (the maximum) that cannot be updated by subtraction.

## In ML systems

Rate limiters (requests in the last minute), rolling latency percentiles, the longest stretch of a routing trace that
fits an expert cache, the shortest stretch of logs that explains an incident, and packing variable-length sequences
into batches under a token budget.

## Exercises in this track

[Pairs of models that fit one GPU](#/gym/algo/pair_budget),
[Shortest run of batches that reaches a token target](#/gym/algo/shortest_token_run),
[Longest stretch with few distinct experts](#/gym/algo/few_distinct_window) and
[Shortest log window that covers every tag](#/gym/algo/cover_all_tags).

## Further reading

- Python's [`collections.deque`](https://docs.python.org/3/library/collections.html#collections.deque), the
  structure behind fixed-size windows that need more than a running sum.
- CP-Algorithms, [Minimum stack / minimum queue](https://cp-algorithms.com/data_structures/stack_queue_modification.html),
  for windows whose summary cannot be maintained by subtraction.
- Steven Skiena, *The Algorithm Design Manual*, the chapter on sorting and searching, for why sorting first unlocks so many
  linear-time scans.
