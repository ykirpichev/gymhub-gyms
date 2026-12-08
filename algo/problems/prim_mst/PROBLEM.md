# Wire the racks (Prim's algorithm)

**Level:** medium   **Teaches:** Prim's algorithm, dense versus sparse graphs, the cut property

## Task

A new hall holds `n` GPU racks at integer floor positions `points[i] = [x, y]`. Cable runs along the floor grid, so
wiring racks `i` and `j` directly costs their Manhattan distance `|xi - xj| + |yi - yj|`. Any rack may be wired to any
other. Return the least total cable length that connects every rack, directly or through other racks.

Every pair of racks is a possible edge, so the graph is complete: `n·(n-1)/2` edges. Listing and sorting all of them,
as Kruskal's algorithm would, costs `O(n² log n)` time and `O(n²)` memory. Prim's algorithm needs neither.

## Arguments

| Name     | Type              | Role                                                      |
| -------- | ----------------- | --------------------------------------------------------- |
| `points` | `list[list[int]]` | `[x, y]` per rack, `0 <= x, y <= 10^6`; at least one rack |
| returns  | `int`             | the minimum total cable length (`0` for one rack)         |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<int>>& points);
```

In Rust:

```rust
pub fn solve(points: Vec<(i64, i64)>) -> i64
```

In C++ each point is a 2-element `vector<int>`; in Rust a tuple `(x, y)`. Keep the total in `long long` or `i64`.

## Rules

- Two racks may share a position; wiring them costs `0`.
- The answer can pass 2³¹ in the benchmark.

## Example

```
points = [[0, 0], [2, 2], [3, 10], [5, 2], [7, 0]]
start at rack 0; cheapest reachable: rack 1 (cost 4)
from {0, 1}: rack 3 (cost 3 from rack 1)
from {0, 1, 3}: rack 4 (cost 4 from rack 3)
from {0, 1, 3, 4}: rack 2 (cost 9 from rack 1)
result = 4 + 3 + 4 + 9 = 20
```

## How to think about it

Grow one tree from rack 0. Keep, for every rack outside the tree, `best[v]`: the cheapest cable from `v` to any rack
already inside. Each round, move the outside rack with the smallest `best` into the tree, add that cost, and lower
`best` for the others using the new rack. On a complete graph that is `n` rounds of `O(n)` work: `O(n²)` time and
`O(n)` memory, with no edge list at all. The cut property says each chosen cable is safe: it is the cheapest edge
leaving the current tree.

## Tests

One rack, two racks at the same spot, racks on a line, ties between equal cables, and random halls up to 600 racks.
Benchmark input: 1,500 racks. `bench` fails if the median is over **2000 ms** in Python.
