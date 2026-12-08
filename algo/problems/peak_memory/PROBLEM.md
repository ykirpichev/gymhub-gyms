# Peak memory of a training step

**Level:** medium   **Teaches:** event sweeps, ordering ties, weighted overlap

## Task

A memory profiler logged every tensor allocated during one training step: `[start, end, size]` means `size` bytes are live from time `start` up to, but not including, time `end`. Return `[peak, time]`: the largest total number of bytes live at the same moment, and the **earliest** time at which that total is reached.

With no allocations, return `[0, 0]`.

## Arguments

| Name     | Type              | Role                                                                          |
| -------- | ----------------- | ----------------------------------------------------------------------------- |
| `allocs` | `list[list[int]]` | `[start, end, size]` with `0 <= start < end` and `size >= 1`, in any order     |
| returns  | `list[int]`       | `[peak, time]`                                                                |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<vector<int>>& allocs);
```

In Rust:

```rust
pub fn solve(allocs: Vec<(i64, i64, i64)>) -> (i64, i64)
```

In C++ each allocation is a 3-element `vector<int>` `{start, end, size}`; in Rust a tuple. Return `[peak, time]`.

## Rules

- A buffer freed at time `t` no longer counts at `t`: `[0, 4, 8]` and `[4, 9, 8]` never live together, so the peak is `8`.
- The peak is about bytes, not about how many buffers are live: one 10-byte buffer beats three 1-byte ones.

## Example

```
allocs = [[0, 10, 4], [2, 5, 3], [5, 8, 6], [9, 12, 2]]
t = 0: 4      t = 2: 4 + 3 = 7      t = 5: 4 + 6 = 10 (the 3 was freed at 5)
t = 8: 4      t = 9: 4 + 2 = 6      t = 10: 2
result = [10, 5]
```

## How to think about it

Live memory only changes at a start or an end. Turn each allocation into two events, `+size` at `start` and `-size` at `end`, sort the events by time, and keep a running total. Apply **all** events at the same time before you compare with the peak, so a free and an allocation at the same moment do not count together.

## Tests

No allocations, one allocation, a free and an allocation at the same moment, one large buffer against several small ones, a peak reached twice, nested lifetimes, unsorted input, and random logs up to 3,000 allocations. Benchmark input: 200,000 allocations. `bench` fails if the median is over **1,200 ms** in Python. Adding up every live buffer at every event time takes far longer.
