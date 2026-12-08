# When does the cold plate leak?

**Level:** medium   **Teaches:** union-find, virtual nodes, online connectivity

## Task

A liquid-cooling plate is an `n × n` grid of cells, all sealed at first. Stress tests open cells one at a time, in the
order given by `opens` (each `[row, col]`, every cell at most once). Coolant leaks through the plate as soon as some
chain of open cells, moving up, down, left or right, joins a cell of the top row (`row = 0`) to a cell of the bottom
row (`row = n - 1`).

Return how many cells had been opened when the plate first leaks (a number from `1` to `len(opens)`), or `-1` if it
never leaks.

## Arguments

| Name    | Type              | Role                                                    |
| ------- | ----------------- | ------------------------------------------------------- |
| `n`     | `int`             | the grid side, `>= 1`                                   |
| `opens` | `list[list[int]]` | `[row, col]` cells in the order they open, all distinct |
| returns | `int`             | the 1-based step of the first leak, or `-1`             |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(int n, vector<vector<int>>& opens);
```

In Rust:

```rust
pub fn solve(n: usize, opens: Vec<(usize, usize)>) -> i64
```

In C++ each cell is a 2-element `vector<int>`; in Rust a tuple `(row, col)`.

## Rules

- With `n = 1`, the single cell is both top and bottom: opening it leaks at once.
- Diagonal neighbours do not connect.

## Example

```
n = 3
opens = [[0, 1], [2, 1], [1, 0], [1, 2], [1, 1]]
after step 4 the open cells are (0,1) (2,1) (1,0) (1,2): no chain from top to bottom
step 5 opens (1,1), joining (0,1) - (1,1) - (2,1)
result = 5
```

## How to think about it

Re-checking connectivity with a BFS after every step costs `O(n²)` per step, `O(n⁴)` in all. Instead keep the open
cells in a union-find. Add two virtual sites, TOP joined to every open top-row cell and BOTTOM joined to every open
bottom-row cell. Opening a cell is a few unions with its open neighbours; the plate leaks exactly when TOP and BOTTOM
are in the same set.

## Tests

`n = 1`, a straight column, a plate that never leaks, a diagonal staircase (no leak without the corners), the
example, and random orders up to `n = 60`. Benchmark input: `n = 400`, all 160,000 cells in random order. `bench`
fails if the median is over **1500 ms** in Python.
