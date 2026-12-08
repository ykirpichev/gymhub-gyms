# Which tokens repeat inside each window?

**Level:** hard   **Teaches:** Mo's algorithm, offline query ordering, square-root decomposition

## Task

A tokenised training document is a list of token ids. A data-quality script asks many window questions: for a query
`[l, r]`, how many distinct token ids occur **at least twice** in `tokens[l..r]` (both ends included)? Return the
answer for each query, in the order given.

## Arguments

| Name      | Type              | Role                                                    |
| --------- | ----------------- | ------------------------------------------------------- |
| `tokens`  | `list[int]`       | token ids, `0 <= id <= 10^5`, `1 <= len <= 50,000`      |
| `queries` | `list[list[int]]` | `[l, r]` with `0 <= l <= r < len(tokens)`, up to 50,000 |
| returns   | `list[int]`       | one count per query                                     |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<int>& tokens, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(tokens: Vec<usize>, queries: Vec<(usize, usize)>) -> Vec<usize>
```

Queries are 2-element `vector<int>`s in C++ and `(l, r)` tuples in Rust, both ends included.

## Rules

- All queries are known up front (offline).

## Example

```
tokens = [7, 3, 7, 9, 3, 3, 1]
[0, 2]: 7 3 7        -> {7}       1
[1, 5]: 3 7 9 3 3    -> {3}       1
[0, 6]: everything   -> {7, 3}    2
[3, 3]: 9            ->           0
result = [1, 1, 2, 0]
```

## How to think about it

Recounting each window costs its length: `O(n · q)` in total. But moving a window one step is `O(1)`: adding a token
bumps its count (and the answer if the count reaches 2); removing one does the reverse. So answer the queries in an
order where the window moves little. **Mo's algorithm**: split positions into blocks of size `B`; sort queries by the
block of `l`, then by `r` (alternating direction per block helps). Within a block, `r` only sweeps once (`O(n)` per
block) and `l` moves at most `B` per query. With `B ≈ n / √q` the total movement is `O(n·√q)`.

## Tests

One token, every token the same, all tokens distinct, windows of length one, the whole list, nested and overlapping
windows, and random lists up to 2,000 tokens. Benchmark input: 50,000 tokens from a Zipf-like vocabulary and 50,000
windows. `bench` fails if the median is over **6000 ms** in Python.
