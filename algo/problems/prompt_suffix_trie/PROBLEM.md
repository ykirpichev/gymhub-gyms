# Substring lookups in a prompt (suffix trie)

**Level:** medium   **Teaches:** suffix tries, "every substring is a prefix of a suffix", counting occurrences per node, why suffix tries are quadratic

## Task

A prompt-caching service keeps a short system prompt `text` and must answer many lookups of the form "how many times does this string occur in the prompt?" (counting overlapping occurrences). It also reports, once, how many **distinct** non-empty substrings the prompt has, which sizes its cache keys.

Return `{"distinct": d, "counts": [...]}` with one count per query, in order.

## Arguments

| Name      | Type        | Role                                                     |
| --------- | ----------- | -------------------------------------------------------- |
| `text`    | `str`       | the prompt, lowercase letters, `1 <= len(text) <= 600`   |
| `queries` | `list[str]` | non-empty lowercase strings                              |
| returns   | `dict`      | `{"distinct": int, "counts": list[int]}`                 |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
struct Answer {
    long long distinct;       // distinct non-empty substrings
    vector<long long> counts; // occurrences of each query
};

Answer solve(string& text, vector<string>& queries);
```

In Rust:

```rust
pub struct Answer {
    pub distinct: i64,    // distinct non-empty substrings
    pub counts: Vec<i64>, // occurrences of each query
}

pub fn solve(text: String, queries: Vec<String>) -> Answer
```

The starter defines the result struct; keep it as it is, because the tests read it.

## Example

```
text = "banana"
suffixes: banana, anana, nana, ana, na, a

queries = ["ana", "na", "ban", "nab", "a"]
"ana" occurs at 1 and 3      2
"na"  at 2 and 4             2
"ban" at 0                   1
"nab"                        0
"a"   at 1, 3, 5             3

distinct substrings: b ba ban bana banan banana a an ana anan anana n na nan nana   = 15

result = {"distinct": 15, "counts": [2, 2, 1, 0, 3]}
```

## How to think about it

Every occurrence of a string `q` in `text` is the start of exactly one suffix, so `q` occurs once for every suffix that begins with `q`. Insert all `n` suffixes into a trie and keep, at every node, how many suffixes passed through it. A lookup walks `q` down from the root: the counter where it stops is the answer, and falling off the trie means 0. Every node except the root is one distinct substring.

## Tests

A single letter, one letter repeated, all letters different, queries longer than the text, the whole text as a query, and random prompts. Benchmark input: a 600-letter prompt and 50,000 queries. `bench` fails if the median is over **500 ms** in Python.
