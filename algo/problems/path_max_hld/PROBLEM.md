# The hottest link on a route through the fabric

**Level:** hard   **Teaches:** heavy-light decomposition, segment trees over chain positions, path queries with point updates

## Task

A cluster's network forms a tree of `n` switches (`edges`), and `values[v]` is the current temperature of switch `v`.
Process `queries` in order. `[0, v, t]` sets switch `v`'s temperature to `t`. `[1, u, v]` asks for the highest
temperature among the switches on the path from `u` to `v`, both ends included. Return the answers to the `[1, ...]`
queries, in order.

## Arguments

| Name      | Type              | Role                                                             |
| --------- | ----------------- | ---------------------------------------------------------------- |
| `n`       | `int`             | number of switches, `1 <= n <= 50,000`                           |
| `edges`   | `list[list[int]]` | `n − 1` pairs `[u, v]` forming a tree on `0 .. n − 1`            |
| `values`  | `list[int]`       | starting temperatures, `-10^9 <= t <= 10^9`                      |
| `queries` | `list[list[int]]` | `[0, v, t]` updates and `[1, u, v]` path questions, up to 50,000 |
| returns   | `list[int]`       | one answer per `[1, u, v]` query                                 |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(int n, vector<vector<int>>& edges, vector<long long>& values, vector<vector<long long>>& queries);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize)>, values: Vec<i64>, queries: Vec<Vec<i64>>) -> Vec<i64>
```

Queries are `vector<long long>`s in C++ and `Vec<i64>`s in Rust (`[kind, a, b]`); edges are pairs.

## Rules

- `u == v` is allowed: the path is the single switch.

## Example

```
n = 6   edges = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5]]   values = [5, 1, 7, 2, 9, 3]
[1, 3, 5]: path 3-1-0-2-5, temperatures 2, 1, 5, 7, 3   -> 7
[0, 2, 0]: switch 2 cools to 0
[1, 3, 5]: now 2, 1, 5, 0, 3                              -> 5
[1, 4, 4]: just switch 4                                  -> 9
result = [7, 5, 9]
```

## How to think about it

Walking the path node by node is `O(n)` per query on a long chain. A segment tree answers range maxima in `O(log n)`
but needs the path to be a range of positions. **Heavy-light decomposition** makes paths into few ranges: at every
node, call the child with the largest subtree heavy and the others light. Lay out each chain of heavy edges at
consecutive positions. Going down a light edge at least halves the subtree size, so any root-to-node path uses at most
`log₂ n` light edges, hence touches at most `log₂ n + 1` chains. A path query climbs from both ends chain by chain,
querying one range per chain, until both ends are on the same chain.

## Tests

One switch, a path graph (one long chain), a star (many light edges), `u == v`, updates on the queried path, negative
temperatures, and random trees up to 2,000 switches. Benchmark input: 50,000 switches in a tree with long chains and
many branches, 50,000 mixed queries. `bench` fails if the median is over **3000 ms** in Python.
