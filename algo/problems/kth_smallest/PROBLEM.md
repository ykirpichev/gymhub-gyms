# The p99 latency without sorting

**Level:** medium   **Teaches:** randomized selection, partitioning, expected running time

## Task

A load test produced `n` request latencies. Return the `k`-th smallest (1-based), for example `k = ceil(0.99 · n)`
for the 99th percentile. Sorting works in `O(n log n)`; do it in expected linear time.

## Arguments

| Name     | Type        | Role                                           |
| -------- | ----------- | ---------------------------------------------- |
| `values` | `list[int]` | latencies, `-10^9 <= v <= 10^9`, at least one  |
| `k`      | `int`       | `1 <= k <= len(values)`                        |
| returns  | `int`       | the `k`-th smallest value, counting duplicates |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<int>& values, int k);
```

In Rust:

```rust
pub fn solve(values: Vec<i64>, k: usize) -> i64
```

The values arrive by value, so you may reorder them in place.

## Rules

- Values repeat a lot in real latency logs; the benchmark has only 1,000 distinct values.

## Example

```
values = [42, 7, 19, 7, 88, 3, 55]   k = 4
pivot 19:  less = [7, 7, 3]  equal = [19]  greater = [42, 88, 55]
3 values are less, so the 4th smallest is the first of "equal"
result = 19
```

## How to think about it

QuickSort recurses into both sides of the pivot; selection only needs the side that holds position `k`. Split the
values into less than, equal to and greater than a pivot. If `k` falls among the "less" values, recurse there; if it
falls among the "equal" ones, the pivot is the answer; otherwise recurse into "greater" with `k` reduced. With a
uniformly random pivot the expected sizes shrink geometrically, so the total work is expected `O(n)`.

## Tests

One value, `k = 1` and `k = n`, all values equal, already sorted and reversed input, negatives, and random lists up
to 50,000 values. Benchmark input: 1,000,000 values with `k` at the 99th percentile. `bench` fails if the median is
over **4000 ms** in Python.
