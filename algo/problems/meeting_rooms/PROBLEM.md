# Meeting rooms

**Level:** medium   **Teaches:** sweep lines over events, sorting two arrays, min-heaps

## Task

Each meeting is a half-open interval `[start, end)`: it occupies a room from `start` up to, but not including, `end`. Return the smallest number of rooms that can hold every meeting, with no two meetings in the same room at the same time.

## Arguments

| Name       | Type              | Role                                                 |
| ---------- | ----------------- | ---------------------------------------------------- |
| `meetings` | `list[list[int]]` | pairs `[start, end]` with `start < end`, unsorted    |
| returns    | `int`             | the minimum number of rooms (0 for no meetings)      |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<vector<int>>& meetings);
```

In Rust:

```rust
pub fn solve(meetings: Vec<(i64, i64)>) -> i64
```

## Rules

- A meeting that ends at time `t` frees its room for a meeting that starts at `t`. `[1, 4)` and `[4, 6)` can share a room.
- Times may be negative and may repeat.

## Example

```
meetings = [[2, 9], [4, 6], [6, 8], [5, 7], [9, 12]]
at time 5 three meetings run: [2, 9), [4, 6) and [5, 7)
[4, 6) ends at 6, exactly when [6, 8) starts, so they share a room: still 3
[2, 9) ends at 9, exactly when [9, 12) starts
result = 3
```

## How to think about it

The answer is the largest number of meetings running at the same moment. That number only changes at a start or an end, so look at those events in time order and keep a running count. At equal times, process ends before starts, because a room freed at `t` can be reused at `t`.

## Tests

Empty input, one meeting, back-to-back meetings, identical meetings, nested meetings, negative times, and random lists up to 3,000 meetings. Benchmark input: 200,000 random meetings. There is no time limit, but checking every pair of meetings is quadratic and very slow.
