# Topic clusters as far apart as possible

**Level:** medium   **Teaches:** single-linkage clustering, minimum spanning trees, the cut property

## Task

You embedded `n` prompts into the plane (`points[i] = [x, y]`, integers) and want to split them into exactly `k`
non-empty topic clusters. The **spacing** of a split is the smallest squared distance between two prompts in
different clusters. Return the largest spacing any split into `k` clusters can have.

The squared distance between `[x1, y1]` and `[x2, y2]` is `(x1 - x2)² + (y1 - y2)²`.

## Arguments

| Name     | Type              | Role                                                           |
| -------- | ----------------- | -------------------------------------------------------------- |
| `points` | `list[list[int]]` | `[x, y]` per prompt, `0 <= x, y <= 10^5`; at least two prompts |
| `k`      | `int`             | number of clusters, `2 <= k <= len(points)`                    |
| returns  | `int`             | the maximum spacing                                            |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<int>>& points, int k);
```

In Rust:

```rust
pub fn solve(points: Vec<(i64, i64)>, k: usize) -> i64
```

In C++ each point is a 2-element `vector<int>`; in Rust a tuple `(x, y)`. Squared distances need `long long` or `i64`.

## Rules

- Prompts may share a position (squared distance `0`).
- Squared distances can pass 2³¹.

## Example

```
points = [[0, 0], [1, 0], [0, 2], [10, 10], [11, 10], [30, 0]]   k = 3
minimum spanning tree edges (squared): 1, 4, 1, 181, 400
drop the two largest (400 and 181): clusters {0,1,2}, {3,4}, {5}
closest prompts in different clusters: 181 apart
result = 181
```

## How to think about it

Kruskal's algorithm merges the closest pair of clusters first. Stop it when `k` clusters remain: the next edge it
would take is the spacing, and no split does better (any other split must cut one of the edges Kruskal already took,
which are no longer than that). Equivalently: build a minimum spanning tree and delete its `k − 1` longest edges; the
answer is the `(k − 1)`-th largest tree edge. All pairs are edges here, so build the tree with array Prim in `O(n²)`.

## Tests

Two prompts, `k = n` (every prompt alone), duplicate positions, ties, two obvious groups, and random sets up to 500
prompts. Benchmark input: 1,200 prompts with `k = 25`. `bench` fails if the median is over **2000 ms** in Python.
