# A latency table for the whole mesh

**Level:** medium   **Teaches:** Floyd-Warshall, dynamic programming over intermediate vertices, negative cycles on the diagonal

## Task

A service mesh has `n` services and one-way hops `[u, v, w]` with latency adjustments `w` (a hop through a cache can
be credited, so `w` may be negative). Return the full table `table[i][j]`: the least total `w` of a route from
service `i` to service `j`, `None` when there is no route, and `0` on the diagonal.

If the mesh has any cycle with a negative total, the table is meaningless: return an empty list.

## Arguments

| Name    | Type                     | Role                                                           |
| ------- | ------------------------ | -------------------------------------------------------------- |
| `n`     | `int`                    | number of services, `1 <= n <= 200`                            |
| `edges` | `list[list[int]]`        | `[u, v, w]`, `-10^4 <= w <= 10^4`; parallel hops allowed       |
| returns | `list[list[int | None]]` | the `n × n` table, or `[]` if a negative cycle exists anywhere |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<vector<optional<long long>>> solve(int n, vector<vector<int>>& edges);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> Vec<Vec<Option<i64>>>
```

Use `optional<long long>` in C++ and `Option<i64>` in Rust for table entries.

## Rules

- A positive self-hop changes nothing; a negative one is a negative cycle.

## Example

```
n = 3   edges = [[0, 1, 5], [1, 2, -2], [0, 2, 4], [2, 0, 1]]
through 0:  1 → 0 not possible; 2 → 0 → 1 = 6
through 1:  0 → 1 → 2 = 3 beats 4
through 2:  1 → 2 → 0 = -1
result = [[0, 5, 3], [-1, 0, -2], [1, 6, 0]]
```

## How to think about it

Number the services `0..n−1`. Let `d_k[i][j]` be the shortest route from `i` to `j` whose intermediate services are
all below `k`. Allowing service `k` as well, the best route either avoids it or goes `i → k → j`, each half using only
services below `k`: `d_{k+1}[i][j] = min(d_k[i][j], d_k[i][k] + d_k[k][j])`. Start from the direct hops and run
`k` from `0` to `n − 1`. A negative value on the diagonal means a negative cycle.

## Tests

One service, no hops, unreachable pairs, parallel hops, a negative self-hop, a negative cycle, and random meshes with
negative hops but no negative cycles up to 80 services. Benchmark input: 200 services, 4,000 hops. `bench` fails if
the median is over **6000 ms** in Python.
