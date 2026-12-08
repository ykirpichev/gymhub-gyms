# Scanning output against a blocklist (Aho-Corasick)

**Level:** hard   **Teaches:** tries, failure links, the Aho-Corasick automaton, aggregating matches over the failure tree

## Task

A safety filter scans generated text against a blocklist of `patterns`. For every pattern, return how many times it occurs in `text`, counting overlapping occurrences. The answer has one count per pattern, in the order given.

## Arguments

| Name       | Type        | Role                                                  |
| ---------- | ----------- | ----------------------------------------------------- |
| `text`     | `str`       | the text to scan, lowercase letters, may be empty     |
| `patterns` | `list[str]` | non-empty lowercase strings; the same pattern may appear twice |
| returns    | `list[int]` | occurrence count of each pattern, in order            |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(string& text, vector<string>& patterns);
```

In Rust:

```rust
pub fn solve(text: String, patterns: Vec<String>) -> Vec<i64>
```

## Example

```
text = "abababcab"
patterns = ["ab", "bab", "abc", "c", "ab", "d"]

"ab"   at 0, 2, 4, 7      4
"bab"  at 1, 3            2   (overlapping)
"abc"  at 4               1
"c"    at 6               1
"ab"   again              4
"d"                       0

result = [4, 2, 1, 1, 4, 0]
```

## How to think about it

Searching for each pattern separately costs a full pass over the text per pattern. Put all patterns in one trie, and add to every trie node a **failure link**: the node for the longest proper suffix of its string that is also in the trie. Then scan the text once, following trie edges and falling back along failure links on a mismatch. At each text position you are at the node of the longest pattern prefix that ends there; every pattern ending there is that node or one of its failure-link ancestors. Instead of walking those chains, count visits per node and push the counts up the failure tree once at the end.

## Tests

An empty text, a pattern longer than the text, duplicate patterns, patterns that are suffixes or prefixes of each other, a single repeated letter, and random texts over a small alphabet. Benchmark input: 200,000 characters of text over 4 letters and 20,000 patterns of up to 10 letters. A separate search per pattern takes over 10 seconds in Python. `bench` fails if the median is over **600 ms** in Python.
