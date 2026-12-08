# Strongly connected services

**Level:** medium   **Teaches:** depth-first search, low-link values, Tarjan's (or Kosaraju's) SCC algorithm, iterative DFS

## Task

A serving stack has `n` services numbered `0 .. n-1`. An edge `[u, v]` means service `u` calls service `v`. Two services are in the same **strongly connected component** when each can reach the other along calls. Such a group can only be deployed, restarted or rate-limited together: a slow member slows everyone in the loop.

Return every strongly connected component as a sorted list of services. Order the components by their smallest service. Every service belongs to exactly one component; a service that is on no cycle is a component of its own.

## Arguments

| Name    | Type              | Role                                             |
| ------- | ----------------- | ------------------------------------------------ |
| `n`     | `int`             | number of services, `>= 1`                       |
| `edges` | `list[list[int]]` | `[u, v]`: `u` calls `v` (directed)               |
| returns | `list[list[int]]` | the components, each sorted, ordered by first element |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<vector<int>> solve(int n, vector<vector<int>>& edges);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> Vec<Vec<usize>>
```

## Rules

- Self-loops and repeated edges can appear. A self-loop does not change the answer.
- The components partition `0 .. n-1`: together they list every service once.

## Example

```
n = 6
edges = [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 3], [5, 4]]

0 -> 1 -> 2 -> 0      a loop: {0, 1, 2}
3 <-> 4               a loop: {3, 4}
5 -> 4                5 reaches 4, but nothing comes back

result = [[0, 1, 2], [3, 4], [5]]
```

## How to think about it

Run one depth-first search over the whole graph. Give each service the time you first reach it (`index`) and track `low`: the earliest index reachable from its DFS subtree through at most one edge back to a service that is still open. When a service finishes with `low == index`, it is the root of a component, and that component is everything above it on a stack of open services. Write the DFS with an explicit stack: a call chain of 100,000 services overflows Python's recursion.

## Tests

One service, no edges, self-loops, parallel edges, one big cycle, a long chain, a graph with many small loops, and random graphs. Benchmark input: `n = 100,000` services with 250,000 calls, including a cycle through every service. `bench` fails if the median is over **1500 ms** in Python.
