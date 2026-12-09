# Skip URLs the crawler has already fetched

**Level:** medium   **Teaches:** Bloom filters, double hashing, false-positive rate, memory versus accuracy

## Task

A data crawler sees URL ids in order and skips any it has probably fetched before, using a **Bloom filter** of `m`
bits (all 0 at the start) and `k` hash functions. For url `x` let `h1 = mix64(x)`, `h2 = mix64(h1)`, and its
positions `p_j = ((h1 + j·h2) mod 2⁶⁴) mod m` for `j = 0..k−1`. If all `k` bits are already 1 the crawler **drops**
the url; otherwise it fetches it and sets those bits. Return the indices (0-based) of the dropped urls, in order.

## Arguments

| Name    | Type        | Role                                                          |
| ------- | ----------- | ------------------------------------------------------------- |
| `urls`  | `list[int]` | url ids in arrival order, up to 200,000, each `0 <= x < 2^62` |
| `m`     | `int`       | bits in the filter, `1 <= m <= 2^24`                          |
| `k`     | `int`       | hash functions, `1 <= k <= 16`                                |
| returns | `list[int]` | indices of the dropped urls                                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<long long>& urls, long long m, int k);
```

In Rust:

```rust
pub fn solve(urls: Vec<u64>, m: u64, k: usize) -> Vec<usize>
```

`mix64` is already in the starter in every language. Do the hashing in unsigned 64-bit arithmetic (`uint64_t` / `u64`, wrapping).

## Rules

- `mix64(x)` is the 64-bit hash every language here uses (splitmix64's finaliser, all arithmetic modulo 2⁶⁴): `z = x + 0x9E3779B97F4A7C15`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`; `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`; return `z ^ (z >> 31)`. The starters include it.

## Example

```
urls = [3, 8, 3, 21, 8, 5]   m = 16   k = 2
every repeat (indices 2 and 4) is dropped; a new url is dropped only if its 2 bits were all set by others
result = [2, 4]
```

## How to think about it

A Bloom filter never forgets: a url seen before has all its bits set, so repeats are always dropped (**no false
negatives**). A new url is dropped by mistake when other urls happened to set all its bits: a **false positive**,
with probability about `(1 − e^(−k·n/m))^k` after `n` insertions. That trade-off is the whole design: `m/n ≈ 10` bits
per item and `k ≈ 7` gives about 1 % false positives, for any url length. Double hashing gets `k` positions from two
hashes at no loss in accuracy.

## Tests

Every url distinct, all repeats, `m = 1` (everything after the first is dropped), `k = 1`, a tiny filter that saturates,
and random streams with repeats. Benchmark: 200,000 urls, `m = 2^21`, `k = 7`. `bench` fails if the median is over
**2500 ms** in Python.
