# Hints for Strongly connected services

## Hint 1

Inside one DFS tree, a component is a contiguous piece of the tree. Its first-discovered service is the component's root. How can a service tell, when it finishes, that nothing below it reaches higher than itself?

## Hint 2

Keep `index[u]` (discovery order) and `low[u]` = the smallest index reachable from `u`'s subtree using tree edges plus one edge to a service that is still on the stack. After exploring a child `v`, set `low[u] = min(low[u], low[v])`. For an edge to an on-stack service `w`, set `low[u] = min(low[u], index[w])`. Edges to finished components are ignored.

## Hint 3

When `u` finishes with `low[u] == index[u]`, pop the stack down to `u`: that is one component. To avoid recursion, keep a stack of `(service, next edge position)` frames and update the parent's `low` when you pop a frame. Kosaraju (DFS order on the graph, then DFS on the reversed graph in reverse finish order) works too.
