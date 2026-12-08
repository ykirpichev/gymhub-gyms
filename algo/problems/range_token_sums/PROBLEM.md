# Tokens processed between two steps

**Level:** easy   **Teaches:** prefix sums, turning many range queries into two lookups each

## Task

`tokens[i]` is the number of tokens a training run processed at step `i`. A dashboard asks many questions of the form
"how many tokens between step `l` and step `r`, inclusive?". Return the answer to each query `[l, r]`.

## Arguments

| Name      | Type              | Role                                         |
| --------- | ----------------- | -------------------------------------------- |
| `tokens`  | `list[int]`       | tokens per step, each `>= 0`; at least one step |
| `queries` | `list[list[int]]` | pairs `[l, r]` with `0 <= l <= r < len(tokens)` |
| returns   | `list[int]`       | one sum per query, in order                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<int>& tokens, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(tokens: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<i64>
```

## Example

```
tokens  = [5, 3, 8, 6, 2, 7]
prefix  = [0, 5, 8, 16, 22, 24, 31]       prefix[i] = sum of tokens[0..i-1]
queries = [[1, 3], [0, 5], [4, 4]]
result  = [17, 31, 2]                     17 = prefix[4] - prefix[1]
```

## How to think about it

Precompute `prefix[i]`, the sum of the first `i` values (with `prefix[0] = 0`). The sum of `tokens[l..r]` is then
`prefix[r + 1] - prefix[l]`: everything up to `r`, minus everything before `l`.

## Tests

One step, whole-range and single-step queries, zeros, and random inputs. Benchmark: 200,000 steps and 200,000 queries.
`bench` fails if the median is over **800 ms** in Python; summing each range afresh is quadratic.
