# Hints for Replicate a dataset at the least egress cost

## Hint 1

Send flow along the cheapest path first. Can that ever be a mistake that a later path needs to undo? How does max flow handle undoing?

## Hint 2

Every link `u → v` with capacity `c` and cost `w` gets a reverse residual link `v → u` with capacity `0` and cost
`−w`. Pushing `f` shards moves `f` units of capacity from one to the other.

## Hint 3

Find each cheapest path with Dijkstra on `w + p[u] − p[v]`, then add the distances to the potentials. The cost of a
path is `p[sink] − p[source]` after the update.
