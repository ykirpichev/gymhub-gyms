# Percentiles of any window (persistent segment tree)

**Level:** hard   **Teaches:** persistence by path copying, segment trees over value ranks, coordinate compression, subtracting versions

## Task

A serving trace records `latency[i]` for request `i`. Dashboards ask for order statistics of arbitrary slices of the trace: "what is the `k`-th smallest latency among requests `l .. r`?" (the median, the p99, and so on, all come down to this).

For each query `[l, r, k]`, return the `k`-th smallest value of `latency[l..r]` (both ends included, `k` counted from 1, duplicates counted separately).

## Arguments

| Name      | Type              | Role                                                       |
| --------- | ----------------- | ---------------------------------------------------------- |
| `latency` | `list[int]`       | the trace, `len >= 1`                                      |
| `queries` | `list[list[int]]` | `[l, r, k]` with `0 <= l <= r < len` and `1 <= k <= r - l + 1` |
| returns   | `list[int]`       | the answer to each query, in order                         |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<long long>& latency, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(latency: Vec<i64>, queries: Vec<(usize, usize, usize)>) -> Vec<i64>
```

## Example

```
latency = [40, 12, 75, 12, 33, 90, 18]
           0   1   2   3   4   5   6

[1, 4, 2] -> sorted(12, 75, 12, 33) = [12, 12, 33, 75] -> 12
[0, 6, 4] -> sorted all = [12, 12, 18, 33, 40, 75, 90] -> 33   (the median)
[2, 6, 5] -> [12, 18, 33, 75, 90] -> 90
[5, 5, 1] -> 90

result = [12, 33, 90, 90]
```

## How to think about it

Replace each latency by its rank among the distinct values. A segment tree over ranks that counts how many values fall in each rank range can find the `k`-th smallest by walking down: go left if the left child holds at least `k` values. Now build one such tree for every **prefix** of the trace: version `i` holds `latency[0 .. i-1]`. Inserting one value changes only `log` nodes on one root-to-leaf path, so copy just those (**path copying**) and share the rest. The window `l .. r` is "version `r + 1` minus version `l`", node by node.

## Tests

One request, windows of length 1, all values equal, `k = 1` and `k` = window length, duplicates, negative values, and random traces. Benchmark input: 50,000 requests and 50,000 queries over long windows. `bench` fails if the median is over **2000 ms** in Python.
