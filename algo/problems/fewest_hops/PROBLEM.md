# Fewest relay hops across a data-center row

**Level:** medium   **Teaches:** greedy by farthest reach, BFS layers without a queue

## Task

Nodes `0 .. n-1` sit in a row. A message at node `i` can be forwarded in one hop to any node `i + 1 .. i + reach[i]`
(a node with `reach[i] = 0` cannot forward). Starting at node `0`, return the **fewest hops** to reach node `n - 1`, or
`-1` if it cannot be reached.

## Arguments

| Name    | Type        | Role                                           |
| ------- | ----------- | ---------------------------------------------- |
| `reach` | `list[int]` | `n >= 1` values, each `>= 0`                   |
| returns | `int`       | the fewest hops, `0` when `n = 1`, or `-1`     |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<int>& reach);
```

In Rust:

```rust
pub fn solve(reach: Vec<i64>) -> i64
```

## Example

```
reach = [2, 3, 1, 1, 4, 0, 1]
0 -> 1 (reach 3) -> 4 (reach 4) -> 6         3 hops
result = 3
```

## How to think about it

Group the nodes by how many hops it takes to reach them. Nodes reachable in `h` hops form a contiguous block, and the
next block ends at the farthest point any of them can forward to. Walk the row once, tracking the end of the current
block and the farthest reach seen.

## Tests

One node, an unreachable end behind a zero, a first node that reaches everything, all ones, and random rows.
Benchmark: 500,000 nodes. `bench` fails if the median is over **1,200 ms** in Python; a BFS that adds every edge is
`O(n · max reach)`.
