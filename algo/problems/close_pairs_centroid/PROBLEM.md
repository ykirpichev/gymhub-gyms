# How many host pairs are within k hops?

**Level:** hard   **Teaches:** centroid decomposition, counting paths through a split point, sorting with two pointers

## Task

A data-centre network is a tree of `n` hosts joined by `edges` (each one hop). A replication policy only allows
pairs of hosts within `k` hops of each other. Return the number of unordered pairs of distinct hosts whose path has at
most `k` edges.

## Arguments

| Name    | Type              | Role                                                |
| ------- | ----------------- | --------------------------------------------------- |
| `n`     | `int`             | number of hosts, `1 <= n <= 20,000`                 |
| `edges` | `list[list[int]]` | `n − 1` pairs `[u, v]` forming a tree               |
| `k`     | `int`             | `1 <= k <= n`                                       |
| returns | `int`             | the number of pairs `{u, v}` with `dist(u, v) <= k` |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(int n, vector<vector<int>>& edges, int k);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize)>, k: usize) -> u64
```

Edges are 2-element `vector<int>`s in C++ and `(u, v)` tuples in Rust.

## Rules

- The answer can pass 2³¹ in C++ and Rust.

## Example

```
n = 6   edges = [[0, 1], [1, 2], [1, 3], [3, 4], [4, 5]]   k = 2
1 hop: the 5 edges
2 hops: 0-2, 0-3, 2-3, 1-4, 3-5
result = 10
```

## How to think about it

BFS from every host is `O(n²)`. Pick a **centroid**: a node whose removal leaves pieces of at most `n/2` nodes (every
tree has one). Every path either passes through the centroid or lies entirely inside one piece. Count the paths
through it: list every node's distance to the centroid, count pairs with `d1 + d2 <= k` by sorting and two pointers,
then subtract the pairs whose two ends are in the same piece (those paths do not really pass through it). Remove the
centroid and recurse into each piece. Pieces halve each level, so there are `O(log n)` levels, each `O(n log n)`.

## Tests

One host, two hosts, a path, a star, `k` larger than the diameter (every pair counts), `k = 1` (the edges), and random
trees up to 2,000 hosts. Benchmark input: 20,000 hosts, a mix of long chains and bushy parts, `k = 40`. `bench` fails
if the median is over **2000 ms** in Python.
