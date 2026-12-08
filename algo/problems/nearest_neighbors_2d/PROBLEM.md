# Route each request to the nearest edge node

**Level:** hard   **Teaches:** kd-trees, branch and bound search, spatial indexes

## Task

A CDN has `n` edge nodes at integer map positions `points[i] = [x, y]`. For each request position in `queries`,
return the index of the nearest node by straight-line distance. When several nodes are equally near, return the
smallest index.

## Arguments

| Name      | Type              | Role                                                 |
| --------- | ----------------- | ---------------------------------------------------- |
| `points`  | `list[list[int]]` | `[x, y]` per node, `0 <= x, y <= 10^6`, at least one |
| `queries` | `list[list[int]]` | `[x, y]` request positions, same range               |
| returns   | `list[int]`       | the nearest node's index per query                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<vector<int>>& points, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(points: Vec<(i64, i64)>, queries: Vec<(i64, i64)>) -> Vec<usize>
```

In C++ points and queries are 2-element `vector<int>`s; in Rust tuples `(x, y)`. `nth_element` and `select_nth_unstable` find a median in linear time.

## Rules

- Compare squared distances, which are integers.
- Nodes may share a position; the smaller index wins.

## Example

```
points = [[2, 3], [5, 4], [9, 6], [4, 7], [8, 1], [7, 2]]
queries = [[9, 2], [3, 6], [6, 3]]
[9, 2]: nearest is [8, 1] (2) -> 4
[3, 6]: nearest is [4, 7] (2) -> 3
[6, 3]: [5, 4] and [7, 2] are both 2 away -> 1
result = [4, 3, 1]
```

## How to think about it

Checking every node per query is `O(n)` each, too slow for many queries. A **2-d tree** splits the nodes at the median
x, then each half at its median y, then x again, and so on. To answer a query, go down to the side that contains it
first, which usually finds a close node quickly. Then, coming back up, visit the other side of a split only if the
splitting line is closer than the best distance found so far; otherwise no node over there can win.

## Tests

One node, every query on a node, duplicate nodes (smallest index), queries far outside the nodes, nodes on a line, and
random sets up to 3,000 nodes and queries. Benchmark input: 30,000 nodes and 10,000 queries. `bench` fails if the
median is over **6000 ms** in Python.
