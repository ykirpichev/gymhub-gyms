# The most frequent tokens in one pass

**Level:** medium   **Teaches:** heavy hitters, the Misra-Gries (frequent items) summary, error bounds of a deterministic sketch

## Task

A tokenizer service wants the hottest token ids in a stream of `n` tokens using only `k` counters. Run the
**Misra-Gries** summary: for each token, if it has a counter, add 1; otherwise, if fewer than `k` counters exist,
create one at 1; otherwise **decrement every counter by 1** (dropping counters that reach 0) and do not store the token.
Return the final counters as `[token, count]` pairs sorted by token.

## Arguments

| Name     | Type              | Role                                                  |
| -------- | ----------------- | ----------------------------------------------------- |
| `tokens` | `list[int]`       | the stream, up to 300,000 ids                         |
| `k`      | `int`             | number of counters, `1 <= k <= 1000`                  |
| returns  | `list[list[int]]` | `[token, count]` for the surviving counters, by token |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<vector<int>> solve(vector<int>& tokens, int k);
```

In Rust:

```rust
pub fn solve(tokens: Vec<i64>, k: usize) -> Vec<Vec<i64>>
```

## Example

```
tokens = [5, 1, 5, 2, 5, 3, 1, 5]   k = 2
5 -> {5:1}   1 -> {5:1, 1:1}   5 -> {5:2, 1:1}   2 -> decrement: {5:1}
5 -> {5:2}   3 -> {5:2, 3:1}   1 -> decrement: {5:1}   5 -> {5:2}
result = [[5, 2]]
```

## How to think about it

Each decrement step removes `k + 1` occurrences at once (one of each of the `k` tracked tokens and the incoming one),
so there are at most `n / (k + 1)` such steps. That gives the guarantee: every counter **underestimates** its token's
true count by at most `n / (k + 1)`, and any token occurring more than `n / (k + 1)` times must survive. A second
pass over the data (if you have one) turns the candidates into exact counts.

## Tests

`k = 1` (the majority-vote algorithm), one token repeated, all tokens distinct, `k` larger than the number of distinct
tokens (exact counts), and Zipf-distributed streams. Benchmark: 300,000 Zipf tokens over 100,000 ids with `k = 100`.
`bench` fails if the median is over **1000 ms** in Python.
