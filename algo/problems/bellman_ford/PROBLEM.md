# Region hops with rebates

**Level:** medium   **Teaches:** Bellman-Ford, negative edge weights, detecting negative cycles

## Task

A scheduler can move a job between `n` cloud regions. Moving from region `u` to region `v` costs `w` credits, and
some moves carry rebates, so `w` can be negative. Starting from region `source`, return the cheapest total cost to
reach every region: a list with one entry per region, `None` for regions that cannot be reached.

If some sequence of moves reachable from `source` returns to its start with a negative total (an endless money
machine), there is no cheapest cost: return an empty list instead.

## Arguments

| Name     | Type               | Role                                                                                   |
| -------- | ------------------ | -------------------------------------------------------------------------------------- |
| `n`      | `int`              | number of regions, `1 <= n <= 1000`                                                    |
| `edges`  | `list[list[int]]`  | `[u, v, w]` one-way moves, `-10^4 <= w <= 10^4`; parallel moves and self-moves allowed |
| `source` | `int`              | the start region                                                                       |
| returns  | `list[int | None]` | cheapest cost per region (`0` for `source`), or `[]` if a negative cycle is reachable  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<optional<long long>> solve(int n, vector<vector<int>>& edges, int source);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, source: usize) -> Vec<Option<i64>>
```

In C++ return `vector<optional<long long>>` (`nullopt` for unreachable); in Rust `Vec<Option<i64>>`. Each edge is a 3-element `vector<int>` in C++ and a tuple `(u, v, w)` in Rust.

## Rules

- A negative cycle that `source` cannot reach does not matter.
- A self-move with negative cost is a negative cycle.

## Example

```
n = 4   source = 0
edges = [[0, 1, 4], [0, 2, 5], [1, 2, -3], [2, 3, 2], [3, 1, 6]]
round 1: dist = [0, 4, 5, ∞] -> relax 1->2: 1, then 2->3: 3
round 2: dist = [0, 4, 1, 3]   nothing changes
cycle 1 -> 2 -> 3 -> 1 costs -3 + 2 + 6 = 5, not negative
result = [0, 4, 1, 3]
```

## How to think about it

Dijkstra's "settle the closest node for good" breaks with negative edges: a later, longer path can still become
cheaper. Bellman-Ford relaxes **every** edge, round after round. After round `i`, each distance is at most the
cheapest path that uses `i` edges; a shortest path without cycles has at most `n − 1` edges, so `n − 1` rounds
suffice, and you can stop early once a round changes nothing. If round `n` still lowers some distance, a negative
cycle is reachable.

## Tests

One region, unreachable regions, a negative self-move, a negative cycle reachable from `source`, one that is not,
parallel moves, and random graphs with negative edges but no negative cycles up to 300 regions. Benchmark input:
1,000 regions and 5,000 moves. `bench` fails if the median is over **4000 ms** in Python.
