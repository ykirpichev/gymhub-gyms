# Trim a feature map by one column

**Level:** medium   **Teaches:** dynamic programming on a grid (shortest path in a DAG), reconstructing the path

## Task

To shrink an image by one pixel column without squashing what matters, remove a **seam**: one pixel per row, from
the top row to the bottom, where each pixel's column is within one of the column above it. Given an `energy` grid
(how much each pixel matters), return the seam with the least total energy, as its column index in each row from top
to bottom.

## Arguments

| Name     | Type              | Role                                                                       |
| -------- | ----------------- | -------------------------------------------------------------------------- |
| `energy` | `list[list[int]]` | `rows × cols` grid, `0 <= energy <= 10^4`, at least one row and one column |
| returns  | `list[int]`       | one column per row, top to bottom, adjacent rows at most one column apart  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<vector<int>>& energy);
```

In Rust:

```rust
pub fn solve(energy: Vec<Vec<i64>>) -> Vec<usize>
```

## Rules

- Any seam with the least energy is accepted.

## Example

```
energy = [[5, 1, 4],
          [3, 9, 2],
          [7, 1, 6]]
best total to reach each pixel:
          [ 5,  1,  4]
          [ 4, 10,  3]
          [11,  4,  9]
cheapest bottom pixel: column 1 (4); came from column 2 (3), which came from column 1 (1)
result = [1, 2, 1]   (1 + 2 + 1 = 4)
```

## How to think about it

The pixels form a DAG: every edge goes one row down. The cheapest seam ending at `(r, c)` extends the cheapest seam
ending at one of the (up to) three pixels above it, so
`dist[r][c] = energy[r][c] + min(dist[r − 1][c − 1], dist[r − 1][c], dist[r − 1][c + 1])`. Fill row by row, keep
which parent won, pick the cheapest pixel in the last row and follow parents up.

## Tests

One row, one column, two columns, ties, a case where the greedy "cheapest next pixel" path loses, and random grids up
to 80 × 80. Benchmark input: 700 × 700. `bench` fails if the median is over **3000 ms** in Python.
