# Hints for Wire the racks (Prim's algorithm)

## Hint 1

Start from any rack. Which rack should join the tree first, and why is that cable safe to take?

## Hint 2

Keep an array `best` over racks not yet in the tree: the cheapest cable to the tree so far. After adding a rack `u`,
only `best[v]` versus `dist(u, v)` can change.

## Hint 3

Do not build the `n²` edge list. Each round is a scan for the smallest `best` plus one pass to update: `O(n)` per
round, `O(n²)` in total. A heap does not help here: there are `O(n²)` updates.
