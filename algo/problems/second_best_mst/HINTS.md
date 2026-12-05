# Hints for A backup spanning tree (second-best MST)

## Hint 1

Compute one minimum spanning tree `T` with Kruskal (cost `C`). If it has fewer than `n - 1` edges, return `-1`. A strictly-more-expensive tree can be reached from `T` by one swap: add a non-tree edge `e = (u, v, w)`, remove a tree edge `f` on the tree path between `u` and `v`. The new cost is `C + w - w(f)`.

## Hint 2

For a fixed `e`, the best `f` is the heaviest path edge with `w(f) < w`. Because `T` is minimum, every path edge has `w(f) <= w`. So `f` is the path maximum `m1` if `m1 < w`; if `m1 == w`, it is the largest path edge strictly below `m1` (call it `m2`), if any.

## Hint 3

Store, for each binary-lifting jump, the largest and the strictly-second-largest edge on it, and merge pairs of jumps: the max of four values and the largest of them that is below that max. Then each non-tree edge costs `O(log n)`.
