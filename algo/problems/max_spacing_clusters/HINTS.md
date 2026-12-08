# Hints for Topic clusters as far apart as possible

## Hint 1

Think of Kruskal's algorithm run on all pairs. What happens to the number of clusters each time it takes an edge, and where should it stop?

## Hint 2

Stopping Kruskal at `k` components is the same as deleting the `k − 1` largest edges of a minimum spanning tree.

## Hint 3

Build the spanning tree with the array version of Prim (the previous exercise) and keep the weights of the `n − 1`
edges it adds. Sort them; the answer is the `(k − 1)`-th largest.
