# Peak memory in any window (sparse table)

**Level:** medium   **Teaches:** sparse tables, idempotent operations, doubling, O(1) range queries on static data

## Task

A profiler recorded the GPU memory in use at every step of a training run: `mem[i]` is the usage at step `i`. The recording is final; it never changes. Analysts then ask many questions of the form "what was the peak between step `l` and step `r`?".

For each query `[l, r]`, return `max(mem[l..r])` (both ends included).

## Arguments

| Name      | Type              | Role                                         |
| --------- | ----------------- | -------------------------------------------- |
| `mem`     | `list[int]`       | memory per step, `len(mem) >= 1`             |
| `queries` | `list[list[int]]` | `[l, r]` with `0 <= l <= r < len(mem)`       |
| returns   | `list[int]`       | the maximum of each window, in order         |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<long long>& mem, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(mem: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<i64>
```

Memory values can pass 2³¹: use `long long` in C++ and `i64` in Rust.

## Example

```
mem = [3, 9, 4, 4, 7, 1, 8, 2]
       0  1  2  3  4  5  6  7

[2, 5] -> max(4, 4, 7, 1) = 7
[0, 7] -> 9
[5, 5] -> 1
[3, 6] -> 8

result = [7, 9, 1, 8]
```

## How to think about it

Precompute `table[k][i] = max(mem[i .. i + 2^k - 1])` for every power of two: `table[k][i] = max(table[k-1][i], table[k-1][i + 2^(k-1)])`. Any window `[l, r]` of length `L` is covered by two windows of length `2^k`, where `2^k` is the largest power of two `<= L`: one starting at `l`, one ending at `r`. They overlap, but for `max` that does not matter.

## Tests

One step, windows of length 1, the whole range, windows whose length is a power of two and one less, negative values, and random queries. Benchmark input: 200,000 steps and 200,000 queries. `bench` fails if the median is over **600 ms** in Python.
