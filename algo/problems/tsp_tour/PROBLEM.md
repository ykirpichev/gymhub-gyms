# One trip through every data centre

**Level:** hard   **Teaches:** dynamic programming over subsets (bitmasks), the travelling salesman problem, NP-hardness in practice

## Task

An engineer must visit `n` data centres to swap hardware, starting and ending at centre `0` and visiting every other
centre exactly once. `dist[i][j]` is the travel time from `i` to `j` (not necessarily equal to `dist[j][i]`). Return
the shortest total travel time of such a round trip.

## Arguments

| Name    | Type              | Role                                                                              |
| ------- | ----------------- | --------------------------------------------------------------------------------- |
| `dist`  | `list[list[int]]` | `n × n` travel times, `1 <= n <= 15`, `0 <= dist[i][j] <= 10^5`, `dist[i][i] = 0` |
| returns | `int`             | the length of the shortest round trip (`0` when `n = 1`)                          |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<int>>& dist);
```

In Rust:

```rust
pub fn solve(dist: Vec<Vec<i64>>) -> i64
```

## Rules

- The trip is a cycle: it starts at centre `0` and returns to it.

## Example

```
dist = [[0, 2, 9, 10],
        [1, 0, 6, 4],
        [15, 7, 0, 8],
        [6, 3, 12, 0]]
0 -> 1 -> 3 -> 2 -> 0 = 2 + 4 + 12 + 15 = 33
0 -> 2 -> 3 -> 1 -> 0 = 9 + 8 + 3 + 1  = 21
... best over all 6 orders
result = 21
```

## How to think about it

Trying all `(n − 1)!` orders is hopeless past `n ≈ 11`. But a partial trip's future depends only on **which** centres
it has seen and **where** it stands, not on the order it took. So let `best[S][j]` be the shortest path that starts at
`0`, visits exactly the set `S` (which contains `j`), and ends at `j`:
`best[S][j] = min over i in S − {j} of best[S − {j}][i] + dist[i][j]`. Encode `S` as a bitmask. The answer closes the
loop: `min over j of best[all][j] + dist[j][0]`.

## Tests

One centre, two centres, asymmetric times, a case where the nearest-neighbour heuristic loses, and random instances
up to 11 centres. Benchmark input: 13 centres. `bench` fails if the median is over **4000 ms** in Python.
