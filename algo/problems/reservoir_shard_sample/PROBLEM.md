# A fixed-size sample of an endless log

**Level:** easy   **Teaches:** reservoir sampling, uniform sampling from a stream, reproducible randomness from a hash

## Task

A training job streams request ids from a log too large to store, and the eval team wants `k` of them chosen
**uniformly at random**, without knowing the length of the log in advance. Use reservoir sampling (Algorithm R): the
first `k` items fill slots `0..k−1`. Item `i ≥ k` (0-based) draws `j = mix64(seed + i) mod (i + 1)`; if `j < k` it
replaces slot `j`, otherwise it is skipped. Return the slots after the whole stream, in slot order.

## Arguments

| Name    | Type        | Role                                          |
| ------- | ----------- | --------------------------------------------- |
| `items` | `list[int]` | the stream, up to 300,000 ids                 |
| `k`     | `int`       | sample size, `1 <= k`                         |
| `seed`  | `int`       | `0 <= seed <= 10^9`                           |
| returns | `list[int]` | the `min(k, len(items))` sampled ids, by slot |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<int>& items, int k, long long seed);
```

In Rust:

```rust
pub fn solve(items: Vec<i64>, k: usize, seed: u64) -> Vec<i64>
```

`mix64` is already in the starter in every language. Do the hashing in unsigned 64-bit arithmetic (`uint64_t` / `u64`, wrapping).

## Rules

- `mix64(x)` is the 64-bit hash every language here uses (splitmix64's finaliser, all arithmetic modulo 2⁶⁴): `z = x + 0x9E3779B97F4A7C15`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`; `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`; return `z ^ (z >> 31)`. The starters include it.
- If the stream has fewer than `k` items, return all of them.

## Example

```
items = [11, 12, 13, 14, 15, 16]   k = 3   seed = 5
items 0..2 fill the slots; items 3, 4, 5 each draw j = mix64(5 + i) mod (i + 1)
result = [11, 12, 14]
```

## How to think about it

Why is it uniform? Claim: after `i + 1` items, each one is in the sample with probability `k / (i + 1)`. It holds for
the first `k`. Item `i` enters with probability `k / (i + 1)` (the chance `j < k`). An item already in the sample
stays unless item `i` lands on its slot: probability `1 − (k/(i+1))·(1/k) = i/(i+1)`, and `k/i · i/(i+1) = k/(i+1)`.
The randomness here comes from a hash of the position so that every language draws the same numbers and the answer
can be checked exactly; in production you would use a random generator.

## Tests

A stream shorter than `k`, `k = 1`, `k` equal to the stream length, repeated ids, different seeds and random streams.
Benchmark: 300,000 items with `k = 1000`. `bench` fails if the median is over **1000 ms** in Python.
