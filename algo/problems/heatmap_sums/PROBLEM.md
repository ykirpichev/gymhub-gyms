# Rectangle sums over an attention heatmap

**Level:** medium   **Teaches:** 2D prefix sums, inclusion-exclusion

## Task

`grid` is an attention heatmap quantized to integers: `grid[i][j]` is how much query position `i` attended to key
position `j`. An analysis tool asks for the total attention inside many rectangles. Each query `[r1, c1, r2, c2]`
names the rows `r1..r2` and columns `c1..c2`, inclusive. Return the sum of each rectangle.

## Arguments

| Name      | Type              | Role                                                         |
| --------- | ----------------- | ------------------------------------------------------------ |
| `grid`    | `list[list[int]]` | `R` rows of `C` integers, `R, C >= 1`; values may be negative |
| `queries` | `list[list[int]]` | `[r1, c1, r2, c2]` with `0 <= r1 <= r2 < R`, `0 <= c1 <= c2 < C` |
| returns   | `list[int]`       | one sum per query                                            |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<vector<int>>& grid, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(grid: Vec<Vec<i64>>, queries: Vec<(usize, usize, usize, usize)>) -> Vec<i64>
```

In C++ each query is a 4-element `vector<int>` `{r1, c1, r2, c2}`; in Rust a tuple.

## Example

```
grid = [[1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]]
queries = [[0, 0, 1, 1], [1, 1, 2, 2], [0, 0, 2, 2], [2, 0, 2, 2]]
result  = [12, 28, 45, 24]
```

## How to think about it

Let `S[i][j]` be the sum of the rectangle from the top-left corner to row `i - 1`, column `j - 1`. Any rectangle is
then a combination of four such corner sums: take the big one, subtract the strip above and the strip to the left,
and add back the corner you subtracted twice.

## Tests

A single cell, single rows and columns, whole-grid queries, negative values, and random grids. Benchmark: a
600 × 600 grid and 200,000 queries. `bench` fails if the median is over **2,500 ms** in Python; summing each
rectangle cell by cell is far slower.
