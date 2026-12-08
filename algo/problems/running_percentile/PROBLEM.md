# Running p99 latency

**Level:** hard   **Teaches:** two heaps around a moving split, order statistics on a stream, percentile definitions

## Task

Latencies arrive one at a time. After each one, report the `p`-th percentile of all latencies seen so far, using the **nearest-rank** definition: with `n` values sorted ascending, the percentile is the value at 1-based rank `r = ceil(p * n / 100)`.

## Arguments

| Name     | Type        | Role                                   |
| -------- | ----------- | -------------------------------------- |
| `stream` | `list[int]` | values in arrival order (possibly empty) |
| `p`      | `int`       | percentile, `1 <= p <= 100`            |
| returns  | `list[int]` | one percentile per prefix of `stream`  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<int>& stream, int p);
```

In Rust:

```rust
pub fn solve(stream: Vec<i64>, p: usize) -> Vec<i64>
```

## Rules

- `r = ceil(p * n / 100)` is always between `1` and `n`. In integers: `r = (p * n + 99) // 100`.
- `p = 100` is the running maximum, and `p = 50` is the **lower** median for an even count (no averaging).

## Example

```
stream = [120, 80, 95, 300, 90, 85, 100, 110, 70, 400]    p = 90
n = 3:  r = ceil(2.7) = 3, sorted [80, 95, 120]           -> 120
n = 4:  r = ceil(3.6) = 4, sorted [80, 95, 120, 300]      -> 300
n = 10: r = 9, sorted [70, 80, 85, 90, 95, 100, 110, 120, 300, 400]  -> 300
result = [120, 120, 120, 300, 300, 300, 300, 300, 300, 300]
```

## How to think about it

Sorting after every arrival is `O(n^2 log n)`. Keep the `r` smallest values in a max-heap `low` and the rest in a min-heap `high`; the answer is the top of `low`. When a value arrives, put it on the right side, then move values between the heaps until `low` holds exactly the new `r` values. As `n` grows by one, `r` grows by at most one, so only a constant number of moves is ever needed.

## Tests

An empty stream, `p = 50`, `p = 100` and `p = 1`, duplicates, increasing and decreasing streams, negative values, and random streams up to 5,000 values with `p` of 95, 99 and 37. Benchmark input: 200,000 values with `p = 99`. `bench` fails if the median is over **1,200 ms** in Python; inserting into a sorted list (`O(n)` per value) takes far longer.
