# A backup spanning tree (second-best MST)

**Level:** hard   **Teaches:** minimum spanning trees, the exchange argument, path maximum and strict second maximum with binary lifting

## Task

A network team builds its management overlay as a minimum spanning tree of `n` sites, with edges `[u, v, w]` costing `w`. For a backup plan they need the cheapest spanning tree that costs **strictly more** than the minimum one.

Return the total cost of that tree. Return `-1` if the graph is not connected, or if every spanning tree costs the same as the minimum.

## Arguments

| Name    | Type              | Role                                                      |
| ------- | ----------------- | --------------------------------------------------------- |
| `n`     | `int`             | number of sites, `>= 1`                                   |
| `edges` | `list[list[int]]` | `[u, v, w]`: an undirected edge of cost `w` (can be 0 or negative) |
| returns | `int`             | the second-smallest distinct spanning-tree cost, or `-1`  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(int n, vector<vector<int>>& edges);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> i64
```

## Rules

- Parallel edges are separate edges. Self-loops never belong to a spanning tree.
- "Strictly more": a different tree with the same cost as the minimum does not count.

## Example

```
n = 4
edges = [[0, 1, 1], [1, 2, 2], [2, 3, 3], [0, 2, 2], [1, 3, 5]]

minimum spanning tree: 0-1 (1), 1-2 (2), 2-3 (3)                 cost 6
add 0-2 (2), drop 1-2 (2):  0-1, 0-2, 2-3                        cost 6   (not strictly more)
add 0-2 (2), drop 0-1 (1):  1-2, 0-2, 2-3                        cost 7
add 1-3 (5), drop 2-3 (3):  0-1, 1-2, 1-3                        cost 8

result = 7
```

## How to think about it

Some second-best tree differs from a minimum spanning tree in exactly one edge. So try every non-tree edge `(u, v, w)`: adding it closes a cycle with the tree path from `u` to `v`, and you must drop one tree edge from that cycle. To get the smallest strict increase, drop the heaviest path edge that is **lighter** than `w`: the path maximum if it is below `w`, otherwise the largest path edge strictly below the maximum. Binary lifting can keep both values for every jump.

## Tests

One site, a tree (no alternative), a disconnected graph, ties everywhere (answer `-1`), parallel edges, negative costs, and random graphs. Benchmark input: `n = 30,000` sites and 90,000 edges with many equal costs, on a deep tree, so walking each cycle edge by edge is too slow. `bench` fails if the median is over **2000 ms** in Python.
