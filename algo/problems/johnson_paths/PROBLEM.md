# Many route queries on a sparse mesh

**Level:** hard   **Teaches:** Johnson's reweighting, vertex potentials, Dijkstra after Bellman-Ford

## Task

The same kind of mesh as before, but large and sparse: `n` services, one-way hops `[u, v, w]` with `w` possibly
negative. You get many queries `[s, t]`; return the least total `w` from `s` to `t` for each, `None` when there is no
route. If the mesh has any negative cycle, return an empty list.

## Arguments

| Name      | Type               | Role                                                              |
| --------- | ------------------ | ----------------------------------------------------------------- |
| `n`       | `int`              | number of services, `1 <= n <= 600`                               |
| `edges`   | `list[list[int]]`  | `[u, v, w]`, `-10^4 <= w <= 10^4`                                 |
| `queries` | `list[list[int]]`  | `[s, t]` pairs, at least one                                      |
| returns   | `list[int | None]` | one answer per query, or `[]` if a negative cycle exists anywhere |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<optional<long long>> solve(int n, vector<vector<int>>& edges, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, queries: Vec<(usize, usize)>) -> Vec<Option<i64>>
```

Return `vector<optional<long long>>` in C++ and `Vec<Option<i64>>` in Rust. Edges are 3-element `vector<int>`s or `(u, v, w)` tuples; queries are pairs.

## Rules

- A table for all pairs (Floyd-Warshall) is too slow for the benchmark; so is Bellman-Ford from every source.

## Example

```
n = 3   edges = [[0, 1, 4], [1, 2, -3], [0, 2, 2]]   queries = [[0, 2], [2, 0], [1, 2]]
potentials from a virtual source joined to every service by 0: h = [0, 0, -3]
reweighted: 0→1: 4 + 0 − 0 = 4,  1→2: −3 + 0 + 3 = 0,  0→2: 2 + 0 + 3 = 5
Dijkstra from 0: 0→2 costs min(4 + 0, 5) = 4 reweighted = 4 − h[0] + h[2] = 1
result = [1, None, -3]
```

## How to think about it

Dijkstra is fast but needs non-negative weights. Give every service a potential `h[v]` and use
`w'(u, v) = w + h[u] − h[v]`. Along any route from `s` to `t` the potentials telescope: its reweighted length is its
real length plus `h[s] − h[t]`, the same shift for every route, so shortest routes stay shortest. Choosing `h[v]` as
the shortest distance from a virtual source joined to everyone by `0`-weight hops makes every `w'` non-negative
(the triangle inequality `h[v] <= h[u] + w`). Bellman-Ford computes `h` once, and finds negative cycles on the way.

## Tests

One service, queries with no route, a query from a service to itself, a negative cycle away from every query, and
random sparse meshes with negative hops up to 200 services. Benchmark input: 600 services, 3,000 hops and 2,000
queries from 150 different sources. `bench` fails if the median is over **6000 ms** in Python.
