# Counting routes through a pipeline DAG

**Level:** medium   **Teaches:** topological order (Kahn's algorithm), DP over a DAG, counting modulo a prime

## Task

A data pipeline is a directed acyclic graph of `n` stages numbered `0 .. n-1`. An edge `[u, v]` is a hand-off from stage `u` to stage `v`; two different hand-offs between the same stages are two different edges. A **route** is a sequence of edges leading from `src` to `dst`. Two routes differ when they differ in at least one edge.

Return the number of routes from `src` to `dst`, modulo `1,000,000,007`. Testing every route is one reason to know this number before you start.

## Arguments

| Name    | Type              | Role                                     |
| ------- | ----------------- | ---------------------------------------- |
| `n`     | `int`             | number of stages, `>= 1`                 |
| `edges` | `list[list[int]]` | `[u, v]`: a hand-off from `u` to `v`     |
| `src`   | `int`             | first stage                              |
| `dst`   | `int`             | last stage                               |
| returns | `int`             | number of routes modulo `1,000,000,007`  |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(int n, vector<vector<int>>& edges, int src, int dst);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize)>, src: usize, dst: usize) -> i64
```

## Rules

- The graph has no directed cycle (and so no self-loop).
- `src == dst` has exactly one route: the empty one.
- If `dst` cannot be reached, the answer is `0`.

## Example

```
n = 5   src = 0   dst = 4
edges = [[0, 1], [0, 2], [1, 3], [2, 3], [2, 3], [3, 4], [1, 4]]

ways[0] = 1
ways[1] = 1                       (0->1)
ways[2] = 1                       (0->2)
ways[3] = ways[1] + 2 * ways[2]   = 3   (two separate 2->3 edges)
ways[4] = ways[3] + ways[1]       = 4

result = 4
```

## How to think about it

The number of routes into a stage is the sum, over the edges entering it, of the routes into the edge's start. That is a recurrence you can evaluate in any order where a stage comes after all its predecessors: a topological order. The count grows exponentially (a ladder of 60 diamonds already has 2^60 routes), so reduce modulo the prime as you go.

## Tests

`src == dst`, an unreachable target, parallel edges, stages that feed nothing, a deep chain of diamonds whose count overflows 64 bits, and random DAGs. Benchmark input: `n = 100,000` stages with 300,000 edges. `bench` fails if the median is over **1500 ms** in Python.
