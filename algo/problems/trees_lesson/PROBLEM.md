# Lesson: trees and spanning trees

A tree is the simplest connected graph: `n` nodes, `n − 1` edges, exactly one path between any two nodes. That one
path is what makes trees fast: questions about pairs of nodes become questions about a path, and paths in a rooted
tree go up to a common ancestor and down again.

## Rooting and the LCA

Pick a root and compute each node's parent and depth (BFS: no recursion needed). The path between `a` and `b` goes
up from `a` to their **lowest common ancestor** and down to `b`, so its length is
`depth[a] + depth[b] − 2·depth[lca]`.

**Binary lifting** stores the `2^k`-th ancestor of every node: `up[k][v] = up[k−1][up[k−1][v]]`. Any upward walk is
one jump per set bit of its length, and the LCA takes `O(log n)`: equalize depths, then lift both nodes by every jump
that keeps them apart.

```mermaid
flowchart TB
  r((r)) --> x((x))
  x --> a1((·))
  a1 --> a((a))
  x --> b1((·))
  b1 --> b2((·))
  b2 --> b((b))
  b -. "lift by 1: now level with a" .-> b2
```

Each jump can carry an aggregate of the edges it skips: the minimum bandwidth, the maximum weight, a sum. Then a path
query is `O(log n)` too.

## Spanning trees: two properties

- **Cut property**: across any split of the nodes, a lightest crossing edge belongs to some minimum spanning tree.
  Kruskal and Prim are this property applied greedily.
- **Cycle property**: on any cycle, a strictly heaviest edge belongs to no minimum spanning tree.

From these follow the "MST variants": the widest path between two nodes always lies on a **maximum** spanning tree;
the second-best spanning tree differs from the best by one swap (add an edge, drop the heaviest edge on the cycle it
closes); and the cost of forcing an edge into the tree is "its weight minus the path maximum".

## Tree DP and rerooting

Bottom-up DP over a rooted tree (children before parents: reverse BFS order) computes subtree sizes, sums and
heights. **Rerooting** gets the answer for **every** root in a second, top-down pass, whenever moving the root across
one edge changes the answer in `O(1)`. For the sum of distances, crossing edge `p – c` of length `w` brings the
`size[c]` nodes below `c` closer by `w` and pushes the other `n − size[c]` away by `w`.

## In ML systems

Model lineage and checkpoint trees (the most recent common ancestor of two fine-tunes), widest routes in a cluster
network, backup topologies, placing a parameter server or aggregator in a tree-shaped network, and hierarchical
clustering trees.

## Exercises in this track

[Common ancestors in a checkpoint lineage](#/gym/algo/lca_queries),
[Widest route between hosts](#/gym/algo/bottleneck_paths), [A backup spanning tree](#/gym/algo/second_best_mst) and
[Where to put the parameter server](#/gym/algo/distance_sums).

## Further reading

- CP-Algorithms: [LCA with binary lifting](https://cp-algorithms.com/graph/lca_binary_lifting.html),
  [LCA with an Euler tour and RMQ](https://cp-algorithms.com/graph/lca.html),
  [second-best minimum spanning tree](https://cp-algorithms.com/graph/second_best_mst.html) and
  [heavy-light decomposition](https://cp-algorithms.com/graph/hld.html) (path queries with updates).
- Bender and Farach-Colton, [The LCA Problem Revisited](https://doi.org/10.1007/10719839_9), LATIN 2000: LCA and
  range-minimum queries are the same problem.
- Jeff Erickson, *Algorithms*, chapter 7 (minimum spanning trees):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
