# Autocomplete ranked by popularity

**Level:** hard   **Teaches:** tries, precomputing answers per node, ranking with tie-breaks

## Task

A code editor suggests identifiers as you type. `vocab` lists `[word, count]` pairs: how often each word was used. For every prefix in `prefixes`, return up to `k` words that start with it, **most used first**, and in plain string order when counts tie.

## Arguments

| Name       | Type              | Role                                                                   |
| ---------- | ----------------- | ---------------------------------------------------------------------- |
| `vocab`    | `list[list]`      | `[word, count]` pairs, `count >= 1`; a word may appear more than once (add the counts) |
| `prefixes` | `list[str]`       | the queries; a prefix may be empty                                     |
| `k`        | `int`             | the most suggestions per prefix, `>= 1`                                |
| returns    | `list[list[str]]` | one list per prefix                                                    |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<vector<string>> solve(vector<pair<string, int>>& vocab, vector<string>& prefixes, int k);
```

In Rust:

```rust
pub fn solve(vocab: Vec<(String, i64)>, prefixes: Vec<String>, k: usize) -> Vec<Vec<String>>
```

In C++ each vocabulary entry is a `pair<string, int>`; in Rust a tuple `(word, count)`.

## Rules

- A word matches a prefix when `word.startswith(prefix)`: every word matches `""`, and a word matches itself.
- Rank by total count, descending, then by string order (`"adagrad" < "adam"`).

## Example

```
vocab = [["transformer", 90], ["triton", 120], ["tensor", 300], ["token", 300],
         ["tokenizer", 45], ["torch", 500], ["train", 200]]
k = 3
"t"   -> ["torch", "tensor", "token"]          tensor and token tie at 300: string order
"to"  -> ["torch", "token", "tokenizer"]
"tr"  -> ["train", "triton", "transformer"]
"tri" -> ["triton"]
"x"   -> []
```

## How to think about it

Scanning the whole vocabulary for each prefix is `O(V)` per query, far too slow for thousands of keystrokes. Queries share structure: every prefix is a node of a trie built from the vocabulary. If every node already knows its best `k` words, a query is just a walk down the trie. You can fill those lists cheaply by inserting the words **best first**: each node keeps the first `k` words that pass through it.

## Tests

An empty vocabulary, the empty prefix, repeated words, count ties, a word that is a prefix of another, `k` larger than the matches, and random vocabularies up to 5,000 words. Benchmark input: 60,000 words and 60,000 prefixes with `k = 5`. `bench` fails if the median is over **2,500 ms** in Python; scanning every word per prefix takes far longer.
