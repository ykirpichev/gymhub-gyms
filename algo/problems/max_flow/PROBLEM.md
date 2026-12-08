# Checkpoint replication bandwidth (max flow)

**Level:** hard   **Teaches:** flow networks, residual graphs, augmenting paths, Dinic's algorithm

## Task

A checkpoint must be copied from storage site `src` to training site `dst` across a network of `n` sites numbered `0 .. n-1`. Each link `[u, v, c]` carries at most `c` GB/s from `u` to `v` (one way). Data can be split and routed along many paths at once, and every intermediate site forwards exactly what it receives.

Return the highest total rate, in GB/s, at which `dst` can receive data from `src`.

## Arguments

| Name    | Type              | Role                                              |
| ------- | ----------------- | ------------------------------------------------- |
| `n`     | `int`             | number of sites, `>= 2`                           |
| `links` | `list[list[int]]` | `[u, v, c]`: a one-way link from `u` to `v`, `c >= 0` |
| `src`   | `int`             | sending site                                      |
| `dst`   | `int`             | receiving site, `!= src`                          |
| returns | `int`             | the maximum flow from `src` to `dst`              |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(int n, vector<vector<long long>>& links, int src, int dst);
```

In Rust:

```rust
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, src: usize, dst: usize) -> i64
```

Capacities can reach 10¹², so in C++ a link is a `vector<long long>` `{u, v, c}`; in Rust a tuple `(u, v, c)`.

## Rules

- Several links can join the same pair in the same or opposite directions; each has its own capacity.
- A link `[u, v, c]` does not carry data from `v` to `u`. Add `[v, u, c]` for a two-way cable.
- Self-loops can appear and carry nothing useful.

## Example

```
n = 4   src = 0   dst = 3
links = [[0, 1, 3], [0, 2, 2], [1, 2, 5], [1, 3, 2], [2, 3, 3]]

route 0 -> 1 -> 3        2
route 0 -> 2 -> 3        2
route 0 -> 1 -> 2 -> 3   1    (link 2 -> 3 is now full: 2 + 1 = 3)
links out of 0 are full: 3 + 2 = 5

result = 5
```

## How to think about it

Push flow along a path that still has spare capacity, then repeat. The catch is that a greedy choice of path can block a better one. So whenever you send `f` along `u -> v`, add `f` of capacity on a **reverse** edge `v -> u`: a later path may use it to cancel that flow. When no path with spare capacity is left, the flow is maximum. Picking paths in BFS order (Edmonds-Karp) bounds the number of rounds; Dinic's algorithm finds all shortest paths of one length in a single phase.

## Tests

A single link, no route, parallel and antiparallel links, a greedy trap that needs a reverse edge, zero-capacity links, large capacities, and random networks. Benchmark input: `n = 5,000` sites in 100 layers with 60,000 links and capacities up to 10^6. One BFS path at a time (Edmonds-Karp) takes about a minute in Python; Dinic takes well under a second. `bench` fails if the median is over **1000 ms** in Python.
