# Hints for Widest route between hosts (bottleneck paths)

## Hint 1

Claim: some widest route between any two hosts uses only links of a maximum spanning forest. Think about a widest route that uses a link outside the forest: the forest path between that link's ends uses only links at least as wide (otherwise Kruskal would have picked the link). Swap it in.

## Hint 2

So: Kruskal from widest to narrowest with union-find; keep the chosen links as a forest. Two hosts in different trees get `-1`. Otherwise the answer is the minimum link on the tree path between them.

## Hint 3

Root every tree, BFS for depth and parent, and store `up[k][v]` together with `low[k][v]` = the narrowest link among the `2^k` steps above `v`. Lifting `a` and `b` to their LCA (as in the LCA exercise) while taking the minimum of the `low` values you jump over gives the answer in `O(log n)`.
