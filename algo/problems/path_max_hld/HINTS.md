# Hints for The hottest link on a route through the fabric

## Hint 1

Why does a path query on a segment tree need the path's nodes at consecutive positions? Which paths have that property if you number nodes in a good DFS order?

## Hint 2

Compute subtree sizes, pick the heaviest child of each node, and number nodes so that each heavy chain is a
contiguous block (visit the heavy child first). Record each node's chain head.

## Hint 3

Query `u, v`: while their heads differ, take the one whose head is deeper, query `[pos[head], pos[node]]`, and jump
to the head's parent. Then both are on one chain: query between them.
