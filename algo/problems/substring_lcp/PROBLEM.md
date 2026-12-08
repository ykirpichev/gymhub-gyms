# Where two spans of a corpus stop agreeing

**Level:** hard   **Teaches:** polynomial rolling hashes, collision probability, binary search on a monotone predicate

## Task

A deduplication job asks many questions about one long `text`: for a query `[a, b]`, how many characters do the
suffixes starting at `a` and at `b` share before they first differ? Return the length of the longest common prefix
of `text[a:]` and `text[b:]` for every query.

## Arguments

| Name      | Type              | Role                                                  |
| --------- | ----------------- | ----------------------------------------------------- |
| `text`    | `str`             | lowercase letters, `1 <= len <= 200,000`              |
| `queries` | `list[list[int]]` | `[a, b]` pairs, `0 <= a, b < len(text)`, up to 50,000 |
| returns   | `list[int]`       | the common-prefix length per query                    |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(string& text, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(text: String, queries: Vec<(usize, usize)>) -> Vec<usize>
```

Queries are 2-element `vector<int>`s in C++ and `(a, b)` tuples in Rust.

## Rules

- `a == b` is allowed: the answer is then `len(text) − a`.

## Example

```
text = "abcabcabd"
[0, 3]: "abcabcabd" vs "abcabd"  -> "abcab", 5
[1, 4]: "bcabcabd" vs "bcabd"    -> 4
[0, 6]: "abc..." vs "abd"        -> 2
[2, 2]: the same suffix          -> 7
[8, 5]: "d" vs "abd"             -> 0
result = [5, 4, 2, 7, 0]
```

## How to think about it

Comparing character by character costs the answer's length per query, which is large on repetitive text. A
**polynomial hash** `H(w) = Σ w[i]·B^(L−1−i) mod M` can be computed for every prefix in one pass, and then the hash
of any substring follows in `O(1)`: `H(text[i:j]) = h[j] − h[i]·B^(j−i)`. "The first `L` characters agree" is
monotone in `L`, so binary search on `L` with hash comparisons gives each answer in `O(log n)`.

## Tests

Equal starts, the last character, no common prefix, a text of one repeated letter (answers as long as the text), a
periodic text, and random texts up to 20,000 characters with 5,000 queries. Benchmark input: 200,000 characters of a
nearly periodic text and 50,000 queries. `bench` fails if the median is over **5000 ms** in Python.
