# Split layers into equal shards

**Level:** medium   **Teaches:** backtracking over subsets, memoizing on a bitmask, why order of choices matters

## Task

A model has `len(sizes)` layers with the given sizes (in MB). You want to place them on `k` devices so that every
device holds **exactly the same total**. Any layer can go to any device (they need not be contiguous). Return whether
this is possible.

## Arguments

| Name    | Type        | Role                                          |
| ------- | ----------- | --------------------------------------------- |
| `sizes` | `list[int]` | `1 <= len(sizes) <= 18`, each size `>= 1`     |
| `k`     | `int`       | `1 <= k <= len(sizes)`                        |
| returns | `bool`      | whether an equal split exists                 |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
bool solve(vector<int>& sizes, int k);
```

In Rust:

```rust
pub fn solve(sizes: Vec<i64>, k: i64) -> bool
```

## Example

```
sizes = [4, 3, 2, 3, 5, 2, 1]   k = 4      total 20, target 5 per device
[5] [4, 1] [3, 2] [3, 2]                   -> True

sizes = [2, 2, 2, 2, 3, 3]   k = 3         total 14: not divisible by 3   -> False
```

## How to think about it

The target per device is `total / k`. Fill devices one at a time: pick layers for the current device until it reaches
the target exactly, then start the next. The state is just **which layers are used** (the current device's fill is
`used_total % target`), so a set of used layers that failed once will fail again: remember it.

## Tests

`k = 1`, `k = len(sizes)`, a total not divisible by `k`, a layer bigger than the target, many equal sizes, and random
instances, both solvable and not. Benchmark: 18 layers, `k = 3` or `4`, instances with no solution. `bench` fails if the
median is over **3,000 ms** in Python; trying every assignment of layers to devices is `k^18`, billions.
