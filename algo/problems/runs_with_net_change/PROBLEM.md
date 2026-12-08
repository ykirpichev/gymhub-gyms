# Runs of steps with a given net loss change

**Level:** medium   **Teaches:** prefix sums with a hash map, counting subarrays when values can be negative

## Task

`deltas[i]` is the change in validation loss (in thousandths) between evaluation `i` and the one before it; changes can
be negative or positive. Count the **contiguous, non-empty runs** of evaluations whose changes add up to exactly `k`.

## Arguments

| Name     | Type        | Role                                     |
| -------- | ----------- | ---------------------------------------- |
| `deltas` | `list[int]` | changes, any sign; may be empty          |
| `k`      | `int`       | the net change to look for (any sign)    |
| returns  | `int`       | the number of runs `(l, r)` with that sum |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<int>& deltas, long long k);
```

In Rust:

```rust
pub fn solve(deltas: Vec<i64>, k: i64) -> i64
```

## Example

```
deltas = [3, -1, -2, 4, -4, 1]   k = 0
prefix = [0, 3, 2, 0, 4, 0, 1]
runs summing to 0:  [3, -1, -2]  (0..2)    [4, -4]  (3..4)    [3, -1, -2, 4, -4]  (0..4)
result = 3
```

## How to think about it

A run `l..r` sums to `k` exactly when `prefix[r + 1] - prefix[l] = k`, that is, when an earlier prefix equals
`prefix[r + 1] - k`. Walk left to right keeping a count of every prefix value seen so far.

## Tests

Empty input, all zeros with `k = 0` (every run counts), negative `k`, no matching run, and random inputs. Benchmark:
300,000 evaluations. `bench` fails if the median is over **1,500 ms** in Python. A sliding window does not work here:
with negative values, shrinking a window can raise its sum.
