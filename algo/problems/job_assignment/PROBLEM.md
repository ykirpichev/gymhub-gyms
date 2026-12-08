# One training job per node at the least cost

**Level:** hard   **Teaches:** the assignment problem, the Hungarian algorithm, LP duality and potentials

## Task

`n` training jobs must go to `n` GPU nodes, one job per node. `cost[i][j]` is how many minutes job `i` would take on
node `j` (data locality, memory fit). Return the least possible total minutes of an assignment.

## Arguments

| Name    | Type              | Role                                                          |
| ------- | ----------------- | ------------------------------------------------------------- |
| `cost`  | `list[list[int]]` | an `n × n` matrix, `1 <= n <= 300`, `0 <= cost[i][j] <= 10^6` |
| returns | `int`             | the minimum total cost of a perfect assignment                |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<long long>>& cost);
```

In Rust:

```rust
pub fn solve(cost: Vec<Vec<i64>>) -> i64
```

## Example

```
cost = [[4, 1, 3],
        [2, 0, 5],
        [3, 2, 2]]
greedy row by row: job 0 -> node 1 (1), job 1 -> node 0 (2), job 2 -> node 2 (2)   = 5
check others: 0->0, 1->1, 2->2 = 4 + 0 + 2 = 6;  0->2, 1->1, 2->0 = 3 + 0 + 3 = 6 ...
result = 5
```

## How to think about it

Trying all `n!` assignments is hopeless, and greedy choices fail. Think of **prices**: give each job a potential `u[i]`
and each node a potential `v[j]` with `u[i] + v[j] <= cost[i][j]` everywhere. Any assignment costs at least
`Σ u + Σ v`, so if you find an assignment using only **tight** pairs (`u[i] + v[j] = cost[i][j]`), it is optimal.
The **Hungarian algorithm** adds jobs one at a time: from the new job, search alternating paths over tight pairs;
when stuck, raise the potentials of the reached jobs and lower those of the reached nodes by the smallest slack,
which makes a new pair tight without breaking the others. When the search reaches a free node, flip the path.

## Tests

A 1×1 matrix, all equal costs, a case where the greedy choice per row fails, zeros on the diagonal, large costs, and
random matrices up to 60×60. Benchmark input: 300×300 with structured costs. `bench` fails if the median is over **8000 ms** in Python.
