# Rolling peak latency

**Level:** medium   **Teaches:** monotonic deques, time-based sliding windows, amortized analysis

## Task

An inference server logs one sample per finished request: `times[i]` (seconds, non-decreasing) and `latencies[i]` (milliseconds). A dashboard shows, after every request, the worst latency of the recent past. For each `i`, report the largest `latencies[j]` over the samples `j <= i` with `times[j] > times[i] - window`.

## Arguments

| Name        | Type        | Role                                                      |
| ----------- | ----------- | --------------------------------------------------------- |
| `times`     | `list[int]` | request completion times, non-decreasing (possibly empty) |
| `latencies` | `list[int]` | latency of each request, same length as `times`           |
| `window`    | `int`       | window length in seconds, `>= 1`                          |
| returns     | `list[int]` | one value per request                                     |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<int>& times, vector<int>& latencies, int window);
```

In Rust:

```rust
pub fn solve(times: Vec<i64>, latencies: Vec<i64>, window: i64) -> Vec<i64>
```

## Rules

- The window for sample `i` is `(times[i] - window, times[i]]`, and it always contains sample `i` itself.
- Only samples that have already arrived count: a later sample with the same time is not seen yet (`j <= i`).
- Unlike a fixed "last k samples" window, the number of samples in the window changes: a burst of requests fills it, a quiet period empties it.

## Example

```
times     = [0,  1,  4,  5,  9,  10]     window = 5
latencies = [12, 30, 8,  9,  7,  15]
i = 2 (t = 4): window (-1, 4] holds 12, 30, 8      -> 30
i = 3 (t = 5): window (0, 5]  holds 30, 8, 9       -> 30   (t = 0 left the window)
i = 4 (t = 9): window (4, 9]  holds 9, 7           -> 9
result = [12, 30, 30, 30, 9, 15]
```

## How to think about it

Rescanning the window for every sample is `O(n * w)`, which is slow when bursts put thousands of samples in one window. Notice that a sample with a lower latency than a newer one can never be the answer again: the newer one is larger and stays in the window longer. Keep only the samples that might still be a maximum, in a deque ordered by arrival with decreasing latencies.

## Tests

No samples, one sample, `window = 1`, several samples at the same time, a window larger than the whole log, gaps that empty the window, decreasing latencies, and random logs up to 4,000 samples. Benchmark input: 300,000 samples with about 30,000 in each window. `bench` fails if the median is over **900 ms** in Python.
