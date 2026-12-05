# Hints for Checkpoint replication bandwidth (max flow)

## Hint 1

Store edges in flat arrays `to[]` and `cap[]`, adding each link as a pair: edge `2k` is `u -> v` with capacity `c`, edge `2k + 1` is `v -> u` with capacity `0`. Then the partner of edge `e` is `e ^ 1`, and sending `f` along `e` is `cap[e] -= f; cap[e ^ 1] += f`.

## Hint 2

Dinic's phase: BFS from `src` over edges with `cap > 0` to label every site with its distance `level`. Stop if `dst` is unreachable. Otherwise only edges that go from level `d` to level `d + 1` may be used in this phase.

## Hint 3

In the phase, find augmenting paths with DFS over those edges, keeping a pointer `it[u]` to the next edge to try at each site. An edge that leads nowhere is never tried again in this phase, which is what makes a phase `O(V·E)`. Write the DFS with an explicit path stack: a layered graph can be thousands of levels deep.
