# GPU busy time from a kernel trace

**Level:** easy   **Teaches:** sorting intervals, merging overlaps in one sweep, measuring gaps

## Task

A profiler recorded the kernels that ran on one GPU during a training step. Each kernel is a half-open interval `[start, end)` in microseconds. Kernels from different CUDA streams may overlap. The GPU is **busy** at a moment when at least one kernel is running.

Return `[busy, longest_gap]`:

- `busy`: the total time the GPU was busy.
- `longest_gap`: the longest stretch with no kernel running, counted only between the first kernel's start and the last kernel's end. If there is no such stretch, it is `0`.

With no kernels, return `[0, 0]`.

## Arguments

| Name      | Type              | Role                                                                    |
| --------- | ----------------- | ----------------------------------------------------------------------- |
| `kernels` | `list[list[int]]` | `[start, end]` pairs with `0 <= start < end`, in any order (possibly empty) |
| returns   | `list[int]`       | `[busy, longest_gap]`                                                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<vector<int>>& kernels);
```

In Rust:

```rust
pub fn solve(kernels: Vec<(i64, i64)>) -> (i64, i64)
```

In C++ each kernel is a 2-element `vector<int>`; in Rust a tuple `(start, end)`. Return `[busy, longest_gap]` as a vector (C++) or a tuple (Rust).

## Rules

- Intervals are half-open: `[0, 3)` and `[3, 6)` touch, and leave no gap between them.
- Time covered by several kernels at once counts once.

## Example

```
kernels = [[40, 55], [0, 10], [5, 20], [20, 25], [30, 32]]
busy spans:  [0, 25)   [30, 32)   [40, 55)      25 + 2 + 15 = 42
idle gaps:   [25, 30)  [32, 40)                 5 and 8
result = [42, 8]
```

## How to think about it

The overlaps make it hard to add lengths directly. After sorting by start time, though, a kernel can only overlap the busy span you are currently building: either it extends that span, or it starts after the span ends, and the difference between the two is an idle gap.

## Tests

No kernels, one kernel, touching kernels, nested and identical kernels, interleaved streams, and random traces up to 2,000 kernels. Benchmark input: 200,000 kernels. There is no time limit, but marking every microsecond in a set is very slow.
