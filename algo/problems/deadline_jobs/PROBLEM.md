# Most valuable eval jobs before their deadlines

**Level:** medium   **Teaches:** greedy with a heap, "keep the best k so far", scheduling with deadlines

## Task

An evaluation cluster runs one job per hour, starting at hour 0. Each job `[deadline, value]` takes exactly one hour
and is worth `value` only if it **finishes by** `deadline` hours (so it must run in one of the hours
`0 .. deadline - 1`). Choose jobs and an order to maximize the total value, and return that total.

## Arguments

| Name    | Type              | Role                                          |
| ------- | ----------------- | --------------------------------------------- |
| `jobs`  | `list[list[int]]` | `[deadline, value]`, `deadline >= 1`, `value >= 1`; may be empty |
| returns | `int`             | the largest total value                       |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<int>>& jobs);
```

In Rust:

```rust
pub fn solve(jobs: Vec<(i64, i64)>) -> i64
```

## Example

```
jobs = [[2, 50], [1, 10], [2, 20], [1, 40], [3, 30]]
hour 0: [1, 40]    hour 1: [2, 50]    hour 2: [3, 30]      total 120
result = 120
```

## How to think about it

Go through the jobs in order of deadline and tentatively accept each. If the accepted jobs no longer fit (more jobs
than hours before the current deadline), drop the **least valuable** one accepted so far. A min-heap gives you that job
in `O(log n)`.

## Tests

No jobs, all deadlines equal, deadlines far beyond the number of jobs, ties in value, and random inputs. Benchmark:
200,000 jobs. `bench` fails if the median is over **1,500 ms** in Python; filling the latest free hour for each job
by scanning backward is quadratic in the worst case.
