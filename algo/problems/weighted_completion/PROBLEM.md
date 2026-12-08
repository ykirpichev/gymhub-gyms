# Order the fine-tuning queue

**Level:** medium   **Teaches:** greedy scheduling, exchange arguments, comparing ratios without floats

## Task

One GPU runs fine-tuning jobs one after another, with no gaps and no preemption. Job `i` has a priority weight
`jobs[i][0]` and takes `jobs[i][1]` minutes. If job `i` finishes at minute `C_i`, its cost is `weight_i · C_i`.
Choose the order of the jobs and return the least possible total cost `Σ weight_i · C_i`.

## Arguments

| Name    | Type              | Role                                                                         |
| ------- | ----------------- | ---------------------------------------------------------------------------- |
| `jobs`  | `list[list[int]]` | `[weight, minutes]` per job, `1 <= weight, minutes <= 100`; at least one job |
| returns | `int`             | the minimum weighted sum of completion times                                 |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<int>>& jobs);
```

In Rust:

```rust
pub fn solve(jobs: Vec<(i64, i64)>) -> i64
```

In C++ each job is a 2-element `vector<int>`; in Rust a tuple `(weight, minutes)`.

## Rules

- The total can pass 2³¹ in the benchmark.
- Jobs with the same ratio may run in any order between themselves.

## Example

```
jobs = [[3, 5], [1, 2], [4, 2]]
ratios weight/minutes: 0.6, 0.5, 2.0  -> order: job 2, job 0, job 1
job 2 ends at 2   cost 4·2  = 8
job 0 ends at 7   cost 3·7  = 21
job 1 ends at 9   cost 1·9  = 9
result = 38
```

## How to think about it

Look at two jobs that run back to back. Swapping them changes nothing for anyone else: only these two completion
times move. Job `a` then `b` costs `w_a·l_a + w_b·(l_a + l_b)` more than the shared start; `b` then `a` costs
`w_b·l_b + w_a·(l_a + l_b)`. The first is no worse exactly when `w_a·l_b >= w_b·l_a`, that is
`w_a / l_a >= w_b / l_b`. So any order with an adjacent pair out of ratio order can be improved: sort by
`weight / minutes`, largest first.

## Tests

One job, equal ratios, a case where "highest weight first" and "weight minus length" both lose, and random queues up
to 2,000 jobs. Benchmark input: 200,000 jobs. `bench` fails if the median is over **2000 ms** in Python.
