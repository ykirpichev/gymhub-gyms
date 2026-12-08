# Widest route between hosts (bottleneck paths)

**Level:** hard   **Teaches:** the cut and cycle properties of spanning trees, maximum spanning forests, path aggregates with binary lifting

## Task

A cluster has `n` hosts numbered `0 .. n-1` and two-way links `[u, v, b]` of bandwidth `b`. A single transfer follows one route, and its speed is the bandwidth of the slowest link on the route. For each query `[a, b]`, return the best speed a single route from `a` to `b` can reach, or `-1` if no route exists.

## Arguments

| Name      | Type              | Role                                              |
| --------- | ----------------- | ------------------------------------------------- |
| `n`       | `int`             | number of hosts, `>= 2`                           |
| `links`   | `list[list[int]]` | `[u, v, b]`: a two-way link with bandwidth `b >= 1` |
| `queries` | `list[list[int]]` | `[a, b]` with `a != b`                            |
| returns   | `list[int]`       | the widest-route bandwidth per query, or `-1`     |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(int n, vector<vector<int>>& links, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, queries: Vec<(usize, usize)>) -> Vec<i64>
```

## Rules

- Parallel links and self-loops can appear.
- A route may pass through any hosts; only its narrowest link matters.

## Example

```
n = 5
links = [[0, 1, 4], [1, 2, 2], [0, 2, 7], [2, 3, 5], [1, 3, 9]]
queries = [[0, 3], [1, 2], [3, 4]]

0 -> 3:  0-2-3 has min(7, 5) = 5;  0-1-3 has min(4, 9) = 4;  0-2-1-3: min(7, 2, 9) = 2      best 5
1 -> 2:  1-2 = 2,  1-3-2 = min(9, 5) = 5,  1-0-2 = min(4, 7) = 4                           best 5
3 -> 4:  host 4 has no links                                                               -1

result = [5, 5, -1]
```

## How to think about it

Build a **maximum** spanning forest: Kruskal with links sorted from widest to narrowest. The widest route between two hosts always runs along this forest (that is the cycle property: the narrowest link on any cycle is never needed). Then each query asks for the minimum link on the forest path between `a` and `b`. Binary lifting answers that if each jump also remembers the narrowest link it skips over.

## Tests

The example, hosts in different components, parallel links, self-loops, a long chain, ties, and random graphs. Benchmark input: `n = 50,000` hosts, 150,000 links and 50,000 queries. `bench` fails if the median is over **2500 ms** in Python.
