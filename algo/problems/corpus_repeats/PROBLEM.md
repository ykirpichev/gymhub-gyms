# Distinct and repeated substrings of a corpus shard

**Level:** hard   **Teaches:** applying suffix and LCP arrays: counting distinct substrings, finding the longest repeated substring

## Task

Before deduplicating a training shard, a data team wants two statistics of a document `text`:

- `distinct`: the number of distinct non-empty substrings;
- `longest_repeat`: the longest substring that occurs at least twice (occurrences may overlap). If several have that length, return the lexicographically smallest. If no letter repeats, return `""`.

Return `{"distinct": ..., "longest_repeat": ...}`.

## Arguments

| Name    | Type   | Role                                                     |
| ------- | ------ | -------------------------------------------------------- |
| `text`  | `str`  | lowercase letters, `len(text) >= 1`                      |
| returns | `dict` | `{"distinct": int, "longest_repeat": str}`               |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
pair<long long, string> solve(string& text);  // {distinct, longest_repeat}
```

In Rust:

```rust
pub fn solve(text: String) -> (i64, String) // (distinct, longest_repeat)
```

Return `{distinct, longest_repeat}` as a pair (C++) or a tuple (Rust); the tests turn it into the dictionary. `distinct` can pass 2³¹.

## Example

```
text = "abcabcx"

longest repeat: "abc" occurs at 0 and 3; no substring of length 4 occurs twice
distinct substrings: 7·8/2 = 28 substrings in total, and a, ab, abc, b, bc, c
   each appear twice, so 28 - 6 = 22 are distinct

result = {"distinct": 22, "longest_repeat": "abc"}

text = "aaaa"   ->  {"distinct": 4, "longest_repeat": "aaa"}   ("aaa" at 0 and 1, overlapping)
```

## How to think about it

Build the suffix array and LCP array (previous exercise). Every substring is a prefix of a suffix. Walk the suffixes in sorted order: suffix `sa[i]` contributes `n - sa[i]` prefixes, of which the first `lcp[i]` were already counted with the previous suffix. So `distinct = n(n+1)/2 - sum(lcp)`. A substring occurring twice is a common prefix of two suffixes, and the longest common prefix of any two suffixes is found between neighbours in `sa`, so `longest_repeat` has length `max(lcp)`; the first neighbour pair in `sa` that reaches it gives the smallest one.

## Tests

One letter, one letter repeated, no repeats, ties for the longest repeat, overlapping repeats, and random texts. Benchmark input: 50,000 letters with long repeated passages. `bench` fails if the median is over **1200 ms** in Python.
