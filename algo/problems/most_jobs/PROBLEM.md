# Most jobs on one GPU

**Level:** easy   **Teaches:** greedy by earliest finish, proving a greedy choice with an exchange argument

## Task

Each job `[start, end]` needs a GPU for the half-open interval `start <= t < end`. One GPU runs one job at a time and
a job cannot be moved or split. Return the **largest number of jobs** the GPU can run.

## Arguments

| Name    | Type              | Role                                          |
| ------- | ----------------- | --------------------------------------------- |
| `jobs`  | `list[list[int]]` | `[start, end]` with `start < end`; may be empty |
| returns | `int`             | the most jobs that fit without overlapping    |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(vector<vector<int>>& jobs);
```

In Rust:

```rust
pub fn solve(jobs: Vec<(i64, i64)>) -> usize
```

## Example

```
jobs = [[1, 4], [3, 5], [0, 6], [5, 7], [3, 9], [5, 9], [6, 10], [8, 11]]
take [1, 4], then [5, 7] (starts at 5 >= 4), then [8, 11] (starts at 8 >= 7)
result = 3
```

A job ending at 4 and one starting at 4 do not overlap.

## How to think about it

Of all jobs, which one should go first? The one that **ends earliest**: it leaves the most room for the rest. Take it,
discard everything that overlaps it, and repeat. Sorting by end time makes that one pass.

## Tests

No jobs, nested jobs, jobs that touch end to start, identical jobs, and random inputs. Benchmark: 200,000 jobs.
`bench` fails if the median is over **800 ms** in Python.
