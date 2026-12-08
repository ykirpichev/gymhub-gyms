# The cheapest compute plan for any job size

**Level:** hard   **Teaches:** Li Chao trees, the lower envelope of lines, the convex hull trick for DP

## Task

A broker lists compute plans as they appear. Plan `[0, k, m]` charges `m` credits up front plus `k` per GPU-hour (`k`
and `m` may be negative: rebates). A customer query `[1, x]` asks for the cheapest price of a job of `x` GPU-hours
among the plans listed **so far**: `min(k·x + m)`. Process `ops` in order and return the answer to each query.

## Arguments

| Name    | Type              | Role                                                                               |
| ------- | ----------------- | ---------------------------------------------------------------------------------- |
| `ops`   | `list[list[int]]` | `[0, k, m]` inserts and `[1, x]` queries, up to 100,000; the first op is an insert |
| returns | `list[int]`       | the minimum price per query                                                        |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<vector<long long>>& ops);
```

In Rust:

```rust
pub fn solve(ops: Vec<Vec<i64>>) -> Vec<i64>
```

Ops are `vector<long long>`s in C++ and `Vec<i64>`s in Rust: `[0, k, m]` or `[1, x]`.

## Rules

- `-10^6 <= k, x <= 10^6`, `-10^12 <= m <= 10^12`. Prices fit in 64 bits.

## Example

```
ops = [[0, 2, 0], [1, 3], [0, -1, 10], [1, 3], [1, 5], [0, 0, 6], [1, 5]]
x = 3: only 2x            -> 6
x = 3: min(6, -3 + 10)    -> 6
x = 5: min(10, 5)         -> 5
x = 5: min(10, 5, 6)      -> 5
result = [6, 6, 5, 5]
```

## How to think about it

The answer to a query is the lower envelope of the lines at `x`. Scanning every line is `O(lines)` per query. A **Li
Chao tree** is a segment tree over the `x` range where each node keeps one line: the best at the node's midpoint
among the lines that reached it. Inserting a line at a node: compare with the stored one at `mid` and keep the better
there. The loser can still win somewhere, but two lines cross at most once, so it can only win on one side of `mid`:
push it into that child only. A query walks from the root to the leaf for `x` and takes the minimum of the lines on
the way. Both are `O(log C)` for an `x` range of size `C`, and no sorting or convexity trick is needed.

## Tests

One line, parallel lines, identical lines, negative slopes and intercepts, queries at both ends of the range, lines
that win only on a tiny interval, and random streams up to 5,000 ops. Benchmark input: 100,000 ops, half inserts and
half queries. `bench` fails if the median is over **1000 ms** in Python.
