# Longest chain of improving checkpoints

**Level:** hard   **Teaches:** longest monotone subsequence in O(n log n), lengths per position, reconstructing the lexicographically smallest answer

## Task

A training run saved checkpoints in order, and `losses[i]` is the eval loss of checkpoint `i`. The loss is noisy. To show steady progress, pick a **chain** of checkpoints `i1 < i2 < ... < im` whose losses strictly decrease, `losses[i1] > losses[i2] > ... > losses[im]`, as long as possible.

Return the chain's indices. If several chains have the maximum length, return the **lexicographically smallest** list of indices (compare the first index, then the second, and so on). With no checkpoints, return `[]`.

## Arguments

| Name     | Type          | Role                                     |
| -------- | ------------- | ---------------------------------------- |
| `losses` | `list[float]` | eval loss per checkpoint (possibly empty) |
| returns  | `list[int]`   | the chosen indices, increasing           |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<double>& losses);
```

In Rust:

```rust
pub fn solve(losses: Vec<f64>) -> Vec<usize>
```

## Example

```
losses = [2.9, 2.4, 2.6, 2.1, 2.3, 1.8, 1.9, 1.7]
index      0    1    2    3    4    5    6    7
longest chains have 5 checkpoints, for example
  0, 1, 3, 5, 7   (2.9 > 2.4 > 2.1 > 1.8 > 1.7)
  0, 2, 3, 5, 7   (2.9 > 2.6 > 2.1 > 1.8 > 1.7)
the first is smaller at its second index
result = [0, 1, 3, 5, 7]
```

## How to think about it

The length alone is the classic `O(n log n)` patience-sorting problem. For the lexicographically smallest chain you need more: for every checkpoint `i`, the length `longest[i]` of the best chain that **starts** at `i`. Read from right to left, a chain that starts at `i` is increasing, so one patience-sorting pass over the reversed list gives all of these lengths. Then build the answer from the left: take the first checkpoint that can still start a chain of the length you need.

## Tests

No checkpoints, one checkpoint, equal losses, a loss that only goes up or only goes down, a tie between chains, integer losses with spikes, and random noisy curves up to 3,000 checkpoints. Benchmark input: 200,000 checkpoints. `bench` fails if the median is over **1,500 ms** in Python; the `O(n^2)` dynamic program takes far longer.
