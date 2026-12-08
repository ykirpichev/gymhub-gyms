# Hints for How many host pairs are within k hops?

## Hint 1

Fix one node `c`. Which paths pass through `c`, and how can you count those of length at most `k` from the list of distances to `c`?

## Hint 2

Count pairs from all distances (with `c` itself at distance `0`), then subtract, for each neighbour's branch, the
pairs inside that branch: their real path does not go through `c`.

## Hint 3

Choose `c` as a centroid: walk from any node toward a child whose subtree has more than half the nodes until there
is none. Then remove it and handle each remaining piece the same way.
