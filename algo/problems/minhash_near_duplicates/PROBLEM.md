# Near-duplicate documents in a training corpus

**Level:** hard   **Teaches:** MinHash, Jaccard similarity, locality-sensitive hashing (banding), the S-curve

## Task

Deduplicate a corpus of documents, each a list of token-shingle ids (treat each as a **set**). Signatures have
`k = b·r` entries: with salts `s_i = mix64(i)` for `i = 0..k−1`, entry `i` of a document's signature is
`min over its distinct tokens t of (mix64(t) XOR s_i)`. Split signatures into `b` **bands** of `r` consecutive entries.
Two documents are a **candidate pair** if some band is identical in both. Return the candidate pairs `[a, c]`
(`a < c`) whose signatures agree in at least `min_agree` of the `k` positions, sorted.

## Arguments

| Name        | Type              | Role                                                            |
| ----------- | ----------------- | --------------------------------------------------------------- |
| `docs`      | `list[list[int]]` | up to 3,000 non-empty documents of shingle ids, `0 <= t < 2^62` |
| `b`         | `int`             | bands, `1 <= b`                                                 |
| `r`         | `int`             | rows per band, `1 <= r`, `b·r <= 64`                            |
| `min_agree` | `int`             | `0 <= min_agree <= b·r`                                         |
| returns     | `list[list[int]]` | the near-duplicate pairs, sorted                                |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<vector<int>> solve(vector<vector<long long>>& docs, int b, int r, int min_agree);
```

In Rust:

```rust
pub fn solve(docs: Vec<Vec<u64>>, b: usize, r: usize, min_agree: usize) -> Vec<Vec<usize>>
```

`mix64` is already in the starter in every language. Do the hashing in unsigned 64-bit arithmetic (`uint64_t` / `u64`, wrapping).

## Rules

- `mix64(x)` is the 64-bit hash every language here uses (splitmix64's finaliser, all arithmetic modulo 2⁶⁴): `z = x + 0x9E3779B97F4A7C15`; `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`; `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`; return `z ^ (z >> 31)`. The starters include it.
- Tests keep the number of candidate pairs below 100,000.

## Example

```
docs = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [10, 11, 12], [10, 11, 12, 13], [20, 21, 22, 23, 24]]
b = 4   r = 2   min_agree = 4
Jaccard(0, 1) = 5/7 and Jaccard(2, 3) = 3/4: both pairs share a band and agree in enough positions
result = [[0, 1], [2, 3]]
```

## How to think about it

For a random hash, the token with the smallest hash in `A ∪ B` lies in `A ∩ B` with probability `J = |A∩B| / |A∪B|`,
so two signatures agree in each position with probability `J`: the fraction of agreeing positions estimates the
**Jaccard similarity**. Comparing all pairs is `O(n²·k)`. **Banding** finds likely pairs directly: a band matches with
probability `J^r`, so a pair becomes a candidate with probability `1 − (1 − J^r)^b`, an S-curve with its threshold
near `(1/b)^(1/r)`. Bucket each band by its content (a hash map), pair up documents in the same bucket, and only then
check the full signature.

## Tests

Identical documents, disjoint documents, one document, `b = 1` (all positions must match), `r = 1`, `min_agree = 0`
(every candidate counts), and random corpora with planted near-duplicates. Benchmark: 3,000 documents of 40 shingles
with 300 planted near-duplicate families, `b = 8`, `r = 4`. `bench` fails if the median is over **2500 ms** in Python.
