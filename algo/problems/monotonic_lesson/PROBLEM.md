# Lesson: monotonic stacks and deques

"For every element, find the nearest smaller one to its left" and "the maximum of every window of length `k`" look
like `O(n·k)` or `O(n²)` scans. Both fall to the same trick: **throw away elements that can never be the answer
again**. What remains is sorted, so it fits in a stack or a deque, and every element enters and leaves once.

## The monotonic stack

Walk left to right and keep a stack of indices whose values are **increasing** from bottom to top. Before pushing
`a[i]`, pop every index whose value is `≥ a[i]`: those elements are now hidden behind `a[i]` for everything further
right, so they will never again be "the nearest smaller to the left". After popping, the top of the stack (if any) is
the nearest smaller element to the left of `i`.

```mermaid
flowchart LR
  s1["stack: 1, 4, 6"] -- "next value 3: pop 6, pop 4" --> s2["stack: 1, 3"]
  s2 -- "answer for 3: nearest smaller left is 1" --> s3["push 3"]
```

Each index is pushed once and popped at most once, so the whole pass is `O(n)` even though a single step may pop many
elements. That is **amortized** analysis: count the work per element over the whole run, not per step.

The same pass gives, for each element, how far it extends as the minimum: popped elements learn their right boundary
at the moment they are popped. That is the whole solution of the largest rectangle under a histogram, and of
"the biggest contiguous group whose slowest member is this GPU".

## The monotonic deque

For a sliding window maximum, keep a deque of indices with **decreasing** values. On each new element, pop from the
back everything smaller (it can never be a window maximum while the new element is in the window), push the new
index, and pop from the front any index that has left the window. The front is the maximum of the current window.

The window does not have to be a fixed count: with timestamps, "the last `W` seconds" just changes the rule for
popping the front. That is the rolling peak latency exercise.

## Choosing the comparison

Strict (`>`) or non-strict (`≥`) popping decides how ties are attributed. For "nearest strictly smaller" pop `≥`;
for counting each subarray's minimum exactly once, use strict on one side and non-strict on the other. Most bugs in
this family are tie bugs; test with equal values.

## In ML systems

Rolling p-max latency over a time window, the largest model that fits a contiguous group of devices limited by its
smallest memory, the longest stretch of steps where loss kept falling, and "stock span" style monitors over metric
streams.

## Exercises in this track

[Sliding window maximum](#/gym/algo/sliding_window_max), [Rolling peak latency](#/gym/algo/rolling_peak_latency),
[Largest rectangle in a histogram](#/gym/algo/largest_rectangle) and
[Place a tensor-parallel group](#/gym/algo/tensor_parallel_group).

## Further reading

- CP-Algorithms, [Minimum stack / minimum queue](https://cp-algorithms.com/data_structures/stack_queue_modification.html):
  the deque technique and a queue built from two stacks.
- Jeff Erickson, *Algorithms*, on amortized analysis:
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- Python's [`collections.deque`](https://docs.python.org/3/library/collections.html#collections.deque): `O(1)` at
  both ends, unlike `list.pop(0)`.
