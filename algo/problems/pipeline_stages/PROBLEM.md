# Balance pipeline stages

**Level:** medium   **Teaches:** binary search on the answer, monotone feasibility checks, constructing the split

## Task

A model with `len(costs)` layers is trained with pipeline parallelism: the layers are cut into exactly `stages` **contiguous**, non-empty stages, one per GPU, and `costs[i]` is the time layer `i` takes per micro-batch. The pipeline runs at the speed of its slowest stage, so you want to minimize the **bottleneck**, the largest stage total.

Return `[bottleneck, sizes]`, where `sizes[s]` is the number of layers in stage `s`. Several splits can reach the same bottleneck; return the **front-loaded** one: the first stage as long as possible, then the second, and so on.

## Arguments

| Name     | Type        | Role                                          |
| -------- | ----------- | --------------------------------------------- |
| `costs`  | `list[int]` | time per layer, each `>= 1`; at least one     |
| `stages` | `int`       | number of stages, `1 <= stages <= len(costs)` |
| returns  | `list`      | `[bottleneck, sizes]`, `sum(sizes) == len(costs)`, every size `>= 1` |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
pair<long long, vector<int>> solve(vector<int>& costs, int stages);
```

In Rust:

```rust
pub fn solve(costs: Vec<i64>, stages: usize) -> (i64, Vec<usize>)
```

Return `[bottleneck, sizes]`: a `pair` in C++, a tuple in Rust.

## Example

```
costs  = [4, 6, 6, 6, 6, 6, 6, 9]    stages = 4
bottleneck 14 is impossible: a greedy split needs 5 stages  [4, 6] [6, 6] [6, 6] [6] [9]
bottleneck 15 works, front-loaded:
  stage 0 takes 4, 6 (adding the next 6 would make 16)
  stage 1 takes 6, 6    stage 2 takes 6, 6    stage 3 takes 6, 9 = 15
result = [15, [2, 2, 2, 2]]
```

## How to think about it

Guessing the bottleneck `B` makes the problem easy: walk the layers and start a new stage when the next layer would push the current one over `B`. That greedy split uses the fewest stages possible for `B`, and the fewer stages a `B` needs, the larger `B` is. So binary-search the smallest `B` whose greedy split needs at most `stages` stages. Then build the front-loaded split with that `B`, keeping at least one layer for every stage that is still to come.

## Tests

One stage, one stage per layer, one heavy layer, equal layers, a case where front-loading must leave layers for later stages, two layers, and random models up to 2,000 layers. Benchmark input: 100,000 layers and 64 stages. `bench` fails if the median is over **1,200 ms** in Python; trying every bottleneck from the heaviest layer upward takes far longer.
