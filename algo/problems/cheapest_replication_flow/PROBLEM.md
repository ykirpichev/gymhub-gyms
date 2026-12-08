# Replicate a dataset at the least egress cost

**Level:** hard   **Teaches:** minimum-cost flow, residual costs, successive shortest paths, potentials

## Task

A dataset of `need` shards must move from region `source` to region `sink` over one-way `links`
`[u, v, capacity, cost]`: a link carries at most `capacity` shards, each paying `cost` egress credits. Shards may take
different routes. Move as many shards as possible, up to `need`, and among the ways to move that many, pay the least.
Return `[shards moved, total cost]`.

## Arguments

| Name     | Type              | Role                                                                                          |
| -------- | ----------------- | --------------------------------------------------------------------------------------------- |
| `n`      | `int`             | number of regions, `2 <= n <= 300`                                                            |
| `links`  | `list[list[int]]` | `[u, v, capacity, cost]`, `1 <= capacity <= 100`, `0 <= cost <= 1000`; parallel links allowed |
| `source` | `int`             | where the shards start                                                                        |
| `sink`   | `int`             | where they must arrive, `sink != source`                                                      |
| `need`   | `int`             | shards to move, `1 <= need <= 10^6`                                                           |
| returns  | `list[int]`       | `[moved, cost]`; `moved < need` only when the links cannot carry more                         |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(int n, vector<vector<int>>& links, int source, int sink, long long need);
```

In Rust:

```rust
pub fn solve(n: usize, links: Vec<(usize, usize, i64, i64)>, source: usize, sink: usize, need: i64) -> Vec<i64>
```

Return `{moved, cost}`. Links are 4-element `vector<int>`s in C++ and `(u, v, capacity, cost)` tuples in Rust.

## Rules

- Costs are per shard per link, and never negative.

## Example

```
n = 4   source = 0   sink = 3   need = 4
links = [[0, 1, 2, 1], [0, 2, 3, 4], [1, 3, 3, 2], [2, 3, 2, 1], [1, 2, 2, 1]]
cheapest path 0-1-2-3 costs 1 + 1 + 1 = 3 per shard; 0-1 holds 2       -> 2 shards, 6
0-1 and 2-3 are now full. Next cheapest: 0-2, then back along 1-2
(undoing it, −1), then 1-3: 4 − 1 + 2 = 5 per shard                   -> 2 shards, 10
moved 4, cost 16
result = [4, 16]
```

## How to think about it

Greedy routing on the cheapest paths can paint itself into a corner; the fix, as in max flow, is the **residual
graph**: sending a shard along `u → v` opens a reverse link `v → u` with cost `−cost`, which lets a later path undo
the choice and get the cost back. **Successive shortest paths**: repeatedly find the cheapest source-to-sink path in
the residual graph and push as much as it can carry. Reverse links have negative costs, so plain Dijkstra fails;
keep **potentials** `p[v]` (the last shortest distances) and use reduced costs `cost + p[u] − p[v]`, which stay
non-negative on every residual link. That is Johnson's reweighting, updated after each augmentation.

## Tests

A single link, unreachable sink, `need` larger than the maximum flow, zero-cost links, parallel links with different
costs, a case where the cheapest first path must be partly undone, and random networks up to 60 regions. Benchmark
input: 300 regions, 3,000 links. `bench` fails if the median is over **2500 ms** in Python.
