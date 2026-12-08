# The weakest split of a cluster network

**Level:** hard   **Teaches:** global minimum cut, random contraction (Karger), maximum adjacency ordering (Stoer-Wagner)

## Task

A cluster has `n` racks joined by network links; link `[u, v, w]` carries `w` Gbit/s between racks `u` and `v` (in
both directions). The network is only as robust as its weakest split: return the smallest total capacity of links you
would have to cut to separate the racks into two non-empty groups.

## Arguments

| Name    | Type              | Role                                                                                             |
| ------- | ----------------- | ------------------------------------------------------------------------------------------------ |
| `n`     | `int`             | number of racks, `2 <= n <= 150`                                                                 |
| `links` | `list[list[int]]` | `[u, v, w]`, `0 <= u, v < n`, `1 <= w <= 1000`; parallel links add up; `u == v` links do nothing |
| returns | `int`             | the minimum cut capacity (`0` if the network is already disconnected)                            |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(int n, vector<vector<int>>& links);
```

In Rust:

```rust
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>) -> i64
```

In C++ each link is a 3-element `vector<int>`; in Rust a tuple `(u, v, w)`.

## Rules

- Unlike an s-t cut, the two groups are not given: any split into two non-empty groups counts.

## Example

```
n = 4   links = [[0, 1, 3], [1, 2, 1], [2, 3, 4], [3, 0, 2], [0, 2, 1]]
split {0, 1} | {2, 3}: cut 1-2 (1), 3-0 (2), 0-2 (1) = 4
split {1} | {0, 2, 3}: cut 0-1 (3), 1-2 (1)          = 4
split {3} | {0, 1, 2}: cut 2-3 (4), 3-0 (2)          = 6
... every split cuts at least 4
result = 4
```

## How to think about it

**Karger's idea:** contract a uniformly random link (merge its two racks, keep parallel links, drop self-loops) until
two super-racks remain; the links between them form a cut. A fixed minimum cut of capacity `c` survives with
probability at least `2 / (n(n − 1))`, so `O(n² log n)` independent runs find it with high probability. That
explains why contraction works, but for an exact answer use **Stoer-Wagner**: repeatedly grow an ordering by always
adding the rack most tightly connected to those already added; the last rack `t` versus the rest is a minimum cut
between `t` and the previous rack `s`. Record it, merge `s` and `t`, and repeat `n − 1` times.

## Tests

Two racks, disconnected networks, parallel links, self-loops, a cycle, two dense halves joined by one weak link, and
random networks up to 60 racks. Benchmark input: 150 racks, about 3,000 links. `bench` fails if the median is over
**6000 ms** in Python.
