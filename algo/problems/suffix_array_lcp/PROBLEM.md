# Suffix array and LCP of a token log

**Level:** hard   **Teaches:** suffix arrays, prefix doubling, ranks, Kasai's LCP algorithm

## Task

A deduplication job indexes a long log `text` (lowercase letters). Build two arrays:

- the **suffix array** `sa`: the starting positions of all suffixes `text[i:]`, sorted in lexicographic order of the suffixes;
- the **LCP array** `lcp`: `lcp[0] = 0`, and for `i >= 1`, `lcp[i]` is the length of the longest common prefix of the suffixes starting at `sa[i - 1]` and `sa[i]`.

Return `{"sa": sa, "lcp": lcp}`.

## Arguments

| Name    | Type   | Role                                          |
| ------- | ------ | --------------------------------------------- |
| `text`  | `str`  | lowercase letters, `len(text) >= 1`           |
| returns | `dict` | `{"sa": list[int], "lcp": list[int]}`, both of length `len(text)` |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
pair<vector<int>, vector<int>> solve(string& text);  // {sa, lcp}
```

In Rust:

```rust
pub fn solve(text: String) -> (Vec<usize>, Vec<usize>) // (sa, lcp)
```

Return the two arrays as a pair `{sa, lcp}` (C++) or a tuple `(sa, lcp)` (Rust); the tests turn it into the dictionary.

## Rules

- A suffix that is a prefix of another sorts first: `"a" < "ab"`.

## Example

```
text = "abracadabra"

 i  sa[i]  suffix          lcp[i]
 0   10    a                0
 1    7    abra             1
 2    0    abracadabra      4
 3    3    acadabra         1
 4    5    adabra           1
 5    8    bra              0
 6    1    bracadabra       3
 7    4    cadabra          0
 8    6    dabra            0
 9    9    ra               0
10    2    racadabra        2

result = {"sa": [10, 7, 0, 3, 5, 8, 1, 4, 6, 9, 2], "lcp": [0, 1, 4, 1, 1, 0, 3, 0, 0, 0, 2]}
```

## How to think about it

Sorting the suffixes as strings compares up to `n` characters per comparison and needs `O(n²)` memory to hold them. **Prefix doubling** sorts them by their first 1, 2, 4, 8, ... characters: if you know every suffix's rank by its first `k` characters, its rank by the first `2k` is the pair `(rank[i], rank[i + k])`. After `log n` rounds all ranks are distinct. For the LCP array, **Kasai's algorithm** visits suffixes in text order and reuses the previous answer: if the suffix at `i` shares `h` characters with its predecessor in `sa`, the suffix at `i + 1` shares at least `h - 1`.

## Tests

One letter, one letter repeated (the slowest case for doubling), all letters different, periodic texts, and random texts. Benchmark input: 50,000 letters of a periodic text with noise. `bench` fails if the median is over **1000 ms** in Python.
