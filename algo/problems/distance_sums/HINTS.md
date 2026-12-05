# Hints for Where to put the parameter server (rerooting)

## Hint 1

Root the tree at 0. Get a BFS order (so parents come before children) and each node's parent and the latency to it. Iterating that order backwards visits children before parents, which replaces recursion.

## Hint 2

Backwards over the BFS order: `size[p] += size[c]` and `down[p] += down[c] + w * size[c]`, where `down[v]` is the total distance from `v` to the nodes in its own subtree. Then `answer[0] = down[0]`.

## Hint 3

Forwards over the BFS order: `answer[c] = answer[p] + w * (n - 2 * size[c])`. Crossing the link `p - c` makes the `size[c]` nodes under `c` closer by `w` and the remaining `n - size[c]` farther by `w`.
