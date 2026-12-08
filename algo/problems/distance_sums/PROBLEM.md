# Where to put the parameter server (rerooting)

**Level:** medium   **Teaches:** tree DP, subtree sizes, rerooting (moving the root across an edge in O(1))

## Task

A tree-shaped network has `n` workers numbered `0 .. n-1` and `n - 1` links `[u, v, w]` with latency `w`. If the parameter server runs on worker `x`, every other worker talks to it along the unique tree path, and the total latency is the sum of the path lengths from `x` to every worker.

Return, for every worker `x`, that total: `answer[x] = sum of dist(x, y) over all y`.

## Arguments

| Name    | Type              | Role                                                  |
| ------- | ----------------- | ----------------------------------------------------- |
| `n`     | `int`             | number of workers, `>= 1`                             |
| `edges` | `list[list[int]]` | `n - 1` links `[u, v, w]` forming a tree, `w >= 0`    |
| returns | `list[int]`       | `answer[x]` for `x = 0 .. n-1`                        |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(int n, vector<vector<int>>& edges);
```

In Rust:

```rust
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> Vec<i64>
```

## Rules

- The links always form one tree.
- `dist(x, x) = 0`.

## Example

```
n = 5
edges = [[0, 1, 2], [1, 2, 1], [1, 3, 3], [3, 4, 1]]

  0 --2-- 1 --3-- 3 --1-- 4
          |
          1
          |
          2

answer[1] = 2 + 1 + 3 + 4 = 10
answer[0] = 2 + 3 + 5 + 6 = 16      (moving 1 -> 0 across a link of 2: 1 worker gets closer, 4 get farther)
                                    16 = 10 + 2 * (4 - 1)

result = [16, 10, 13, 13, 16]
```

## How to think about it

Running a BFS from every worker is `O(n²)`. Instead, root the tree anywhere and compute, bottom-up, the size of every subtree and the total distance from the root. Then move the root across one link `p -> c` of latency `w`: the `size[c]` workers in `c`'s subtree get `w` closer, the other `n - size[c]` get `w` farther. So `answer[c] = answer[p] + w * (n - 2 * size[c])`, one top-down pass.

## Tests

One worker, two workers, a path, a star, zero-latency links, and random trees. Benchmark input: `n = 100,000` workers on a deep tree. `bench` fails if the median is over **1500 ms** in Python.
