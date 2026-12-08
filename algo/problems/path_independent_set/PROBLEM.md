# Checkpoint stations on a ring road

**Level:** medium   **Teaches:** dynamic programming on a path, reconstructing a solution from a table

## Task

A data pipeline runs through `n` stages in a line. Putting a checkpoint at stage `i` saves `values[i]` minutes of
recompute after a failure, but two checkpoints at neighbouring stages contend for the same disk, so that is not
allowed. Return the stages to checkpoint, in increasing order, so that no two are neighbours and the saved minutes
are as large as possible.

## Arguments

| Name     | Type        | Role                                                                 |
| -------- | ----------- | -------------------------------------------------------------------- |
| `values` | `list[int]` | minutes saved per stage, `0 <= values[i] <= 10^6`; may be empty      |
| returns  | `list[int]` | increasing stage indices, no two consecutive, with the largest total |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<long long>& values);
```

In Rust:

```rust
pub fn solve(values: Vec<i64>) -> Vec<usize>
```

Return the indices as `vector<int>` in C++ and `Vec<usize>` in Rust.

## Rules

- Any optimal choice is accepted.
- The total can pass 2³¹ in the benchmark.

## Example

```
values = [4, 1, 3, 9, 2, 5]
best[i] = max(best[i-1], best[i-2] + values[i])
best    = [4, 4, 7, 13, 13, 18]
walk back: 18 != 13 -> take 5; 13 at 3 != 7 -> take 3; jump to 1: 4 == 4 -> skip; take 0
result = [0, 3, 5]   (4 + 9 + 5 = 18)
```

## How to think about it

Look at the last stage. Either the best set skips it, and is then the best set for the first `n − 1` stages, or it
takes it, and is then that stage plus the best set for the first `n − 2`. So
`best[i] = max(best[i − 1], best[i − 2] + values[i])`, filled left to right. Greedy rules (take the largest value
first, or every other stage) fail. Then walk back from the end: stage `i` was taken exactly when
`best[i − 2] + values[i] > best[i − 1]`.

## Tests

No stages, one stage, two stages, all equal values, zeros, a case where taking the largest value first loses, and
random roads up to 5,000 stages. Benchmark input: 300,000 stages. `bench` fails if the median is over **2000 ms**
in Python.
