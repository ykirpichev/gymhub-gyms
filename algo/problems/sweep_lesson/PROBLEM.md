# Lesson: sorting and sweeping

Many problems about intervals, timelines and traces look like they need to compare everything with everything. Most
of them don't: **sort once, then sweep once**. Sorting costs `O(n log n)` and buys you an order in which every
decision can be made by looking only at the current item and a small summary of the past.

## Sorting as preprocessing

After sorting intervals by start, two facts hold that make a single pass enough:

- An interval can only overlap the intervals **just before it** (the ones whose ends reach past its start). Anything
  earlier ended even sooner.
- The summary of the past you need is tiny: for merging, the end of the current merged block; for counting overlap,
  how many intervals are open.

```mermaid
flowchart LR
  A["intervals in any order"] -- "sort by start: O(n log n)" --> B["sorted"]
  B -- "one pass, O(1) state" --> C["merged blocks / busy time / gaps"]
```

The art is choosing **what to sort by** and **what state to carry**. Sort by start to merge; sort by end to pick the
most non-overlapping intervals (the greedy "earliest finish" rule); sort events to count what is open at any time.

## Sweep lines and events

Turn each interval `[s, e)` into two events, `+1` at `s` and `−1` at `e`, sort the events by time, and walk them
keeping a running total. The total at any moment is the number of open intervals; its maximum is the peak. Two
details decide correctness:

1. **Ties.** If one interval ends at 10 and another starts at 10, do they overlap? Half-open intervals say no, so the
   `−1` must come before the `+1` at equal times. Closed intervals say yes. Sort events by `(time, kind)` with the
   kind ordered on purpose.
2. **Weights.** Replace `±1` by `±bytes` and the same sweep tracks live memory instead of open meetings.

| Sweep state       | Answers                                    | Exercise here |
| ----------------- | ------------------------------------------ | ------------- |
| current block end | merged intervals                           | [Merge intervals](#/gym/algo/merge_intervals) |
| block end + gaps  | busy time and the longest idle gap         | [GPU busy time](#/gym/algo/gpu_busy_time) |
| open count        | the fewest rooms (peak overlap)            | [Meeting rooms](#/gym/algo/meeting_rooms) |
| live bytes        | peak memory and when it happens            | [Peak memory of a training step](#/gym/algo/peak_memory) |

## Divide and conquer

Merge sort is the other face of sorting: split, solve both halves, combine. The combine step sees two **sorted**
halves, and many counting questions about pairs `(i, j)` with `i` in the left half and `j` in the right can be
answered during the merge in linear time. Counting inversions (pairs out of order) is the classic one: when an element
of the right half is placed before `k` remaining left elements, it closes `k` inversions at once.

The cost follows the recurrence `T(n) = 2T(n/2) + O(n) = O(n log n)`. The same pattern finds the closest pair of
points, multiplies big integers (Karatsuba) and drives the FFT.

## In ML systems

Profilers emit kernel traces as intervals; utilization is "merged busy time / wall time". Memory planners sweep
allocation events to find the peak and to pack tensors into fewer bytes. Schedulers sweep reservations to find free
slots. Ranking metrics (Kendall's tau) count inversions between two orderings.

## Exercises in this track

[Merge intervals](#/gym/algo/merge_intervals), [GPU busy time](#/gym/algo/gpu_busy_time),
[Meeting rooms](#/gym/algo/meeting_rooms), [Peak memory of a training step](#/gym/algo/peak_memory) and
[Count inversions](#/gym/algo/count_inversions).

## Further reading

- Jeff Erickson, *Algorithms*, chapter 1 (recursion, merge sort) and chapter 4 (greedy algorithms, interval
  scheduling): [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/), free.
- Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, chapter 2 (merge sort) and the problem on
  inversions.
- CP-Algorithms on [binary search and its variants](https://cp-algorithms.com/num_methods/binary_search.html), which
  pairs with sorted data in the next track.
