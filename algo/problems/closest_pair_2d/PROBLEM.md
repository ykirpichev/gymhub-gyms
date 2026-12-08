# The two closest base stations

**Level:** hard   **Teaches:** divide and conquer in geometry, the strip argument, merging by y

## Task

A telecom map lists `n` base stations at integer coordinates. Two stations closer than a threshold interfere, so the
planners want the smallest distance between any two. Return the smallest **squared** distance
`(x1 − x2)² + (y1 − y2)²` over all pairs.

## Arguments

| Name     | Type              | Role                                                                 |
| -------- | ----------------- | -------------------------------------------------------------------- |
| `points` | `list[list[int]]` | `[x, y]` per station, `-10^8 <= x, y <= 10^8`, at least two stations |
| returns  | `int`             | the smallest squared distance (`0` if two stations share a position) |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
long long solve(vector<vector<int>>& points);
```

In Rust:

```rust
pub fn solve(points: Vec<(i64, i64)>) -> i64
```

In C++ each point is a 2-element `vector<int>`; in Rust a tuple `(x, y)`.

## Rules

- The answer can pass 2³¹.

## Example

```
points = [[0, 0], [7, 1], [3, 5], [9, 9], [4, 6], [10, 2]]
left half by x:  (0,0) (3,5) (4,6)   best 2  ((3,5)-(4,6))
right half:      (7,1) (9,9) (10,2)  best 10 ((7,1)-(10,2))
strip around x = 4..7 within sqrt(2) of the split: no closer pair crosses
result = 2
```

## How to think about it

Sort by `x` and split at the median: the closest pair is in the left half, in the right half, or crosses the split.
Let `d` be the better of the two recursive answers. A crossing pair closer than `d` has both points within `√d` of the
split line, so only that **strip** matters. Sort the strip by `y`; for each point, only points less than `√d` higher can
be closer, and a packing argument shows there are at most a handful of them. Return each half sorted by `y` so the
parent can merge instead of sorting: `O(n log n)` overall.

## Tests

Two points, duplicate points, all points on a vertical line, all on a horizontal line, a grid, a pair that crosses
the split, and random sets up to 20,000 points. Benchmark input: 100,000 points. `bench` fails if the median is over
**6000 ms** in Python.
