# Single points of failure

**Level:** hard   **Teaches:** DFS trees, low-link values, bridges, articulation points, parallel edges

## Task

A training cluster's network has `n` switches numbered `0 .. n-1` and undirected cables `edges`. Find its single points of failure:

- a **bridge** is a cable whose removal leaves two switches that used to be connected unable to reach each other;
- a **cut vertex** (articulation point) is a switch whose removal, with its cables, does the same to two *other* switches.

Return `{"bridges": [...], "cut_vertices": [...]}`. Write each bridge as `[u, v]` with `u < v`, and sort both lists.

## Arguments

| Name    | Type              | Role                                                          |
| ------- | ----------------- | ------------------------------------------------------------- |
| `n`     | `int`             | number of switches, `>= 1`                                    |
| `edges` | `list[list[int]]` | `[u, v]`: an undirected cable                                 |
| returns | `dict`            | `{"bridges": sorted list of [u, v], "cut_vertices": sorted list}` |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
struct Result {
    vector<pair<int, int>> bridges;  // sorted, each with u < v
    vector<int> cut_vertices;        // sorted
};

Result solve(int n, vector<vector<int>>& edges);
```

In Rust:

```rust
pub struct Answer {
    pub bridges: Vec<(usize, usize)>, // sorted, each with u < v
    pub cut_vertices: Vec<usize>,     // sorted
}

pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> Answer
```

The starter defines the result struct; keep it as it is, because the tests read it.

## Rules

- The network can be disconnected. Each connected part is judged on its own.
- Two cables can join the same pair of switches. Then neither of them is a bridge: the other one still carries traffic.
- A cable from a switch to itself is never a bridge and never matters.

## Example

```
n = 7
edges = [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4], [4, 5], [5, 3], [5, 6], [6, 5]]

  0 - 1 - 3 - 4
   \ /     \ /
    2       5 = 6      (two cables between 5 and 6)

cable 1-3 joins two loops: a bridge
5-6 has a spare cable: not a bridge
switch 1 separates {0, 2} from {3, 4, 5, 6}; switch 3 separates 1's side from the rest;
switch 5 separates 6 from everyone

result = {"bridges": [[1, 3]], "cut_vertices": [1, 3, 5]}
```

## How to think about it

Do one DFS. For every switch record `index` (discovery time) and `low`: the earliest index its DFS subtree reaches through one non-tree cable. A tree cable `parent - child` is a bridge when `low[child] > index[parent]`: nothing below the child climbs back above it. A non-root switch is a cut vertex when some child has `low[child] >= index[switch]`; the root is one when it has two or more DFS children. Track the **cable** you came in on, not the parent switch, so a second cable to the parent counts as a way back.

## Tests

One switch, a tree (every cable is a bridge), a cycle (none is), parallel cables, self-loops, disconnected parts, a star, and random sparse networks. Benchmark input: `n = 100,000` switches and 150,000 cables, with a DFS path through all of them. `bench` fails if the median is over **2000 ms** in Python.
