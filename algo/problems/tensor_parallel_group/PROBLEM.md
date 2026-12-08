# Place a tensor-parallel group

**Level:** hard   **Teaches:** monotonic stacks, "nearest smaller element" on both sides, reasoning about which windows can be optimal

## Task

GPUs sit in a row, connected to their neighbours by a fast link, and `free[i]` is the free memory of GPU `i` in GiB. A tensor-parallel group must be a **contiguous** run of `k` GPUs, and every GPU in it holds an equal `1/k` shard of the model. So a group of GPUs `start .. start + k - 1` can hold a model of size `k * min(free[start : start + k])`.

Return `[size, start, k]` for the group that holds the largest model. If several groups tie on `size`, prefer the smallest `k` (fewer GPUs, less communication), then the smallest `start`. If every GPU is full (`size` is `0`), return `[0, 0, 1]`.

## Arguments

| Name    | Type        | Role                                               |
| ------- | ----------- | -------------------------------------------------- |
| `free`  | `list[int]` | free memory per GPU, each `>= 0`; at least one GPU |
| returns | `list[int]` | `[size, start, k]`                                 |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<int>& free);
```

In Rust:

```rust
pub fn solve(free: Vec<i64>) -> (i64, usize, usize)
```

Return `[size, start, k]`: a 3-element vector in C++, a tuple in Rust.

## Example

```
free = [30, 70, 80, 75, 20, 90]
GPU 5 alone:             1 * 90           =  90
GPUs 1..3:               3 * min(70, 80, 75) = 210
GPUs 0..3:               4 * 30           = 120
all six:                 6 * 20           = 120
result = [210, 1, 3]
```

## How to think about it

There are `O(n^2)` groups, too many for large rows. Look at the best group from the side of its weakest GPU `i`: once `free[i]` is the minimum, you want the group as wide as possible, so it stretches left and right until it meets a GPU with **less** free memory. That gives one candidate per GPU, and the nearest smaller GPU on each side can be found for every `i` with a stack in `O(n)`.

## Tests

One GPU, all GPUs full, equal GPUs, both kinds of ties, a full GPU in the middle of the row, increasing memory, a valley, and random rows up to 3,000 GPUs. Benchmark input: 300,000 GPUs. `bench` fails if the median is over **1,000 ms** in Python; the quadratic scan over all groups takes far longer.
