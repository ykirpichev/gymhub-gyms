# Fewest warm workers for a task DAG (path cover)

**Level:** hard   **Teaches:** minimum vertex-disjoint path cover, reduction to bipartite matching, Hopcroft-Karp

## Task

A preprocessing job is a DAG of `n` tasks numbered `0 .. n-1`. An edge `[u, v]` means task `v` reads the output of task `u` directly. A worker keeps the last output it produced in memory, so it runs a **chain**: after a task `u` it may only continue with a task `v` for which `[u, v]` is an edge. Every task is run by exactly one worker, and a worker may run a chain of a single task.

Return the fewest workers that can run all tasks.

## Arguments

| Name    | Type              | Role                                         |
| ------- | ----------------- | -------------------------------------------- |
| `n`     | `int`             | number of tasks, `>= 1`                      |
| `edges` | `list[list[int]]` | `[u, v]`: `v` reads `u`'s output (no cycles) |
| returns | `int`             | the minimum number of chains covering every task once |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(int n, vector<vector<int>>& edges);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> usize
```

## Rules

- Chains are vertex-disjoint: two workers never run the same task.
- A chain follows edges directly; it cannot skip over a task another worker runs.
- Ignore timing: only the split into chains matters.

## Example

```
n = 6
edges = [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [2, 5]]

        1
       / \
  0 -<     >- 3 - 4
       \ /
        2 - 5

chains: 0 -> 1 -> 3 -> 4,   2 -> 5
result = 2
```

## How to think about it

Every chain of `k` tasks uses `k - 1` edges, so `chains = n - (edges used)`. Maximizing edges used is a matching: each task may hand its output to at most one successor on its chain, and each task may receive from at most one predecessor. Give every task a left copy ("hands off") and a right copy ("receives"), add a left-to-right pair for each edge, and find a maximum bipartite matching.

## Tests

One task, no edges, a single chain, a star (one source, many consumers), a diamond, duplicate edges, and random DAGs. Benchmark input: `n = 30,000` tasks with 120,000 edges. `bench` fails if the median is over **2000 ms** in Python.
