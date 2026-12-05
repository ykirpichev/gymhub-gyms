# Hints for Single points of failure

## Hint 1

In a DFS of an undirected graph every non-tree edge joins a node to one of its ancestors (there are no "cross" edges). So the question "can the subtree under `child` reach above `parent` without the tree edge?" decides everything.

## Hint 2

`low[u] = min(index[u], index[w] for every back edge u - w, low[c] for every tree child c)`. Tree edge `p - c` is a bridge iff `low[c] > index[p]`. Non-root `p` is a cut vertex iff some tree child has `low[c] >= index[p]`. The root is a cut vertex iff it has at least two tree children.

## Hint 3

Store edges with ids in the adjacency lists, and skip only the **edge id** you arrived by. Skipping the parent node instead treats a doubled cable as a single one and calls it a bridge. Write the DFS with an explicit stack of `(node, incoming edge id, next neighbour position)`.
