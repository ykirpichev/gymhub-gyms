# Quarantine a compromised segment (min cut)

**Level:** hard   **Teaches:** the max-flow min-cut theorem, reading a cut off the residual graph, the minimal min cut

## Task

A compromised host sits at node `src` of a network with `n` nodes numbered `0 .. n-1`. The parameter servers sit at node `dst`. Each link `[u, v, c]` carries traffic one way, from `u` to `v`, and disabling it costs `c`. Choose a set of links to disable so that no path from `src` to `dst` is left, at the smallest total cost.

Many choices can tie. Return the one that keeps the **fewest** nodes on the compromised side. Precisely: let `S` be the set of nodes `src` can still reach after the cut. Among all cheapest cuts, return the one whose `S` is smallest. That one is unique.

Return `{"cost": total, "links": [...]}`, where `links` is the sorted list of indices (into `links`) of the disabled links: every link from a node in `S` to a node outside `S`.

## Arguments

| Name    | Type              | Role                                                     |
| ------- | ----------------- | -------------------------------------------------------- |
| `n`     | `int`             | number of nodes, `>= 2`                                  |
| `links` | `list[list[int]]` | `[u, v, c]`: one-way link `u -> v`, cost `c >= 1`        |
| `src`   | `int`             | the compromised node                                     |
| `dst`   | `int`             | the protected node, `!= src`                             |
| returns | `dict`            | `{"cost": int, "links": sorted list of link indices}`    |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
struct Cut {
    long long cost;
    vector<int> links;  // indices into `links`, sorted
};

Cut solve(int n, vector<vector<int>>& links, int src, int dst);
```

In Rust:

```rust
pub struct Cut {
    pub cost: i64,
    pub links: Vec<usize>, // indices into `links`, sorted
}

pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, src: usize, dst: usize) -> Cut
```

The starter defines the result struct; keep it as it is, because the tests read it.

## Rules

- Parallel links are separate links with separate indices.
- If `dst` is already unreachable, the answer is `{"cost": 0, "links": []}`.
- A link that points into `S` is never disabled: it carries no traffic out of `S`.

## Example

```
n = 4   src = 0   dst = 3
links = [[0, 1, 4], [0, 2, 2], [1, 3, 2], [2, 3, 5], [1, 2, 1]]
index:    0          1          2          3          4

cheapest cost: 5
  cut {1, 2, 4}: 0->2 (2) + 1->3 (2) + 1->2 (1) = 5    S = {0, 1}
  cut {1, 2}?    no: 0->1->2->3 is still open
  cut {2, 3}:    1->3 (2) + 2->3 (5) = 7               too expensive

result = {"cost": 5, "links": [1, 2, 4]}
```

## How to think about it

The cheapest cut costs exactly as much as the maximum flow (that is the max-flow min-cut theorem). Run max flow. Then search from `src` along edges that still have spare residual capacity: the nodes you reach form a source side `S` of a minimum cut, and it is the smallest such side. The cut is every original link leaving `S`.

## Tests

A single link, an unreachable `dst`, ties between cuts of equal cost, parallel links, links pointing back into `S`, and random networks. Benchmark input: `n = 5,000` nodes in layers with 60,000 links. `bench` fails if the median is over **1200 ms** in Python.
