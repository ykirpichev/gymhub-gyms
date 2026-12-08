# Merge intervals

**Level:** easy   **Teaches:** sort-then-sweep, interval overlap tests

## Task

You get a list of closed intervals `[start, end]` in no particular order. Combine every group of intervals that overlap or touch into one interval, and return the result sorted by start. Two intervals touch when one ends at the exact point where the other starts, as in `[1, 4]` and `[4, 5]`.

## Arguments

| Name        | Type              | Role                                             |
| ----------- | ----------------- | ------------------------------------------------ |
| `intervals` | `list[list[int]]` | pairs `[start, end]` with `start <= end`, unsorted |
| returns     | `list[list[int]]` | disjoint intervals, sorted by start              |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<vector<int>> solve(vector<vector<int>>& intervals);
```

In Rust:

```rust
pub fn solve(intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)>
```

In C++ each interval is a 2-element `vector<int>` `{start, end}`; in Rust a tuple `(start, end)`.

## Rules

- Intervals are inclusive on both ends.
- `[a, b]` and `[c, d]` with `a <= c` belong together when `c <= b`.
- The output must not contain two intervals that overlap or touch.
- An empty input gives an empty output.

## Example

```
intervals = [[11, 14], [3, 4], [5, 9], [4, 6], [20, 21]]
sorted    = [[3, 4], [4, 6], [5, 9], [11, 14], [20, 21]]
[3, 4] and [4, 6] touch, and [5, 9] overlaps them  ->  [3, 9]
result    = [[3, 9], [11, 14], [20, 21]]
```

## How to think about it

Once the intervals are sorted by start, any interval can only merge with the one you built just before it. Keep the last merged interval open and either stretch its end or start a new one. Sorting dominates the cost: O(n log n) time.

## Tests

Empty input, a single interval, touching ends, nested intervals, duplicates, negative coordinates, and random lists up to 2,000 intervals. Benchmark input: 200,000 random intervals. There is no time limit, but a quadratic pairwise merge will be very slow.
