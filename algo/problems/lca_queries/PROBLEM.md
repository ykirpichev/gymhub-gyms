# Common ancestors in a checkpoint lineage (LCA)

**Level:** medium   **Teaches:** rooted trees, depths, binary lifting (jump pointers), lowest common ancestor

## Task

A model registry keeps a lineage tree of `n` checkpoints numbered `0 .. n-1`. Every checkpoint except the base model was fine-tuned from exactly one parent: `parent[i]` is that parent, and `parent[root] == -1` for the single base model.

For each query `[a, b]`, return the **lowest common ancestor**: the checkpoint that is an ancestor of both `a` and `b` (a checkpoint counts as its own ancestor) and is farthest from the root. It is the most recent checkpoint that both descend from, which is where you would look to diff two fine-tunes or merge them.

## Arguments

| Name      | Type              | Role                                                     |
| --------- | ----------------- | -------------------------------------------------------- |
| `parent`  | `list[int]`       | `parent[i]`: the parent of `i`, `-1` for the one root    |
| `queries` | `list[list[int]]` | `[a, b]` pairs of checkpoints                            |
| returns   | `list[int]`       | the LCA of each query, in order                          |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<int> solve(vector<int>& parent, vector<vector<int>>& queries);
```

In Rust:

```rust
pub fn solve(parent: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<usize>
```

## Rules

- `parent` describes one tree: exactly one `-1`, no cycles. A parent may have a larger number than its child.
- `lca(a, a) == a`, and if `a` is an ancestor of `b` then `lca(a, b) == a`.

## Example

```
parent = [-1, 0, 0, 1, 1, 2, 4]

        0
       / \
      1   2
     / \   \
    3   4   5
        |
        6

queries = [[3, 6], [6, 5], [4, 6], [2, 2]]
lca(3, 6) = 1    lca(6, 5) = 0    lca(4, 6) = 4    lca(2, 2) = 2

result = [1, 0, 4, 2]
```

## How to think about it

Walking both nodes up one parent at a time is `O(depth)` per query, which is `O(n)` on a long lineage. Precompute `up[k][v]`, the `2^k`-th ancestor of `v`, from `up[k][v] = up[k-1][up[k-1][v]]`. A query first lifts the deeper node to the other's depth using the bits of the depth difference, then lifts both nodes together by the largest jumps that keep them apart. Their parent is the answer.

## Tests

One checkpoint, a root that is not node 0, parents with larger numbers than their children, ancestor queries, equal nodes, a long chain, a star, and random trees. Benchmark input: `n = 100,000` checkpoints on a deep random tree and 100,000 queries. `bench` fails if the median is over **2000 ms** in Python.
