# Distinct users per day in 16 KB

**Level:** medium   **Teaches:** HyperLogLog, leading-zero counting, harmonic mean, small-range correction

## Task

Estimate how many **distinct** user ids a stream contains, with HyperLogLog using `m = 2^p` registers (all 0). For
each item `x`: `h = mix64(x)`; the register index is the top `p` bits, `idx = h >> (64 − p)`; `rest = (h << p) mod 2⁶⁴`;
`ρ = min(leading zeros of rest as a 64-bit number, 64 − p) + 1`; set `M[idx] = max(M[idx], ρ)`. After the item at
each index in `checkpoints` (sorted, distinct), report the estimate: `α = 0.7213 / (1 + 1.079/m)`,
`E = α·m² / Σ_j 2^(−M[j])`; if `E ≤ 2.5·m` and `V > 0` registers are still 0, report `m·ln(m / V)` instead.

## Arguments

| Name          | Type          | Role                                                         |
| ------------- | ------------- | ------------------------------------------------------------ |
| `items`       | `list[int]`   | user ids, up to 300,000, each `0 <= x < 2^62`                |
| `p`           | `int`         | `4 <= p <= 16`                                               |
| `checkpoints` | `list[int]`   | increasing item indices to report after, up to 3,000         |
| returns       | `list[float]` | the estimate at each checkpoint (checked to a relative 1e-6) |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<double> solve(vector<long long>& items, int p, vector<int>& checkpoints);
```

In Rust:

```rust
pub fn solve(items: Vec<u64>, p: u32, checkpoints: Vec<usize>) -> Vec<f64>
```

`mix64` is already in the starter in every language. Do the hashing in unsigned 64-bit arithmetic (`uint64_t` / `u64`, wrapping).

## Rules

- `mix64(x)` is the 64-bit hash every language here uses (splitmix64's finaliser, all arithmetic modulo 2⁶⁴): `z = x + 0x9E3779B97F4A7C15`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`; `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`; return `z ^ (z >> 31)`. The starters include it.

## Example

```
items = [1, 2, 3, 2, 1, 4, 5, 6, 7, 8]   p = 4   checkpoints = [2, 4, 9]
after 3 items (3 distinct), 5 items (3 distinct), 10 items (8 distinct):
result = [2.1365, 2.1365, 4.6029]   
with only 16 registers the estimates are rough (two of the first three ids share a register); in this small range
they come from linear counting, m·ln(m/V)
```

## How to think about it

In a random 64-bit hash, a run of `ρ − 1` leading zeros has probability `2^(−ρ)`, so seeing one suggests about `2^ρ`
distinct values. A single maximum is noisy; HyperLogLog splits the stream into `m` buckets by the first bits of the
hash, keeps the maximum `ρ` per bucket, and combines the buckets with a **harmonic mean**, which tames outliers. The
relative standard error is about `1.04/√m`: 16,384 registers of 6 bits (12 KB) give 0.8 %. Duplicates hash
identically, so they never change a register. For small counts many registers are still 0, and counting empty
buckets (linear counting) is more accurate.

## Tests

All items equal, fewer items than registers (linear counting), checkpoints at the first and last item, `p = 4` and
`p = 16`, ids that are all distinct, and streams with heavy repetition. Benchmark: 300,000 ids with `p = 14` and
3,000 checkpoints. `bench` fails if the median is over **1500 ms** in Python.
