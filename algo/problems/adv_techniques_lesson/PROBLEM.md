# Lesson: advanced techniques

Each technique in this track removes one specific bottleneck. You usually reach for it after writing the obvious
solution and seeing which factor is too big: a quadratic convolution, a tree path walked node by node, a flow that
ignores cost, a matching tried by brute force, a min over many lines, or range queries that each rescan their range.

## Convolution: FFT and NTT

The distribution of the sum of two independent integer quantities, the product of two polynomials and the
correlation of two signals are all the **convolution** `c[k] = Σ a[i]·b[k−i]`: `O(n·m)` directly. Evaluating both
polynomials at the `N`-th roots of unity (`N ≥ n + m − 1`, a power of two) turns convolution into a pointwise
product, and the **fast Fourier transform** evaluates and interpolates in `O(N log N)` by splitting even and odd
coefficients. Over the complex numbers rounding errors grow with the values; the **number-theoretic transform** does
the same in arithmetic modulo a prime like `998244353 = 119·2²³ + 1`, which has roots of unity of every power-of-two
order up to `2²³`, and is exact.

## Tree paths: heavy-light decomposition

Call the child with the largest subtree **heavy**; the other edges are light. Every light edge at least halves the
subtree size, so any root-to-node path uses `O(log n)` light edges, and a path between two nodes crosses `O(log n)`
**heavy chains**. Number nodes so each chain is a contiguous range (DFS visiting the heavy child first), put a segment
tree over that order, and a path query or update becomes `O(log n)` range operations: `O(log² n)` in total.

## Tree paths, all at once: centroid decomposition

A **centroid** is a node whose removal leaves pieces of at most `n/2` nodes; one always exists. Count (or optimise)
the paths through the centroid, then recurse into each piece. Every node is in `O(log n)` levels, so work linear in
the piece size per level gives `O(n log n)` overall, plus a sort or a Fenwick tree for `O(n log² n)`. Pairs that sit
in the same child subtree are subtracted to avoid counting paths that do not really pass through the centroid.

## Flows with costs, and assignments

**Min-cost flow** sends flow along the **cheapest** augmenting path each time (successive shortest paths). Residual
edges have negative costs, so Dijkstra needs **Johnson potentials**: after each round, set `p(v) += dist(v)`, which
keeps every residual reduced cost `cost + p(u) − p(v)` non-negative. Each augmentation is `O(E log V)`.

The **assignment problem** (n workers, n jobs, a cost per pair) is min-cost flow on a bipartite graph, but the
**Hungarian algorithm** does it in `O(n³)` with a dense matrix: maintain row and column potentials `u, v` with
`u[i] + v[j] ≤ cost[i][j]`, add rows one at a time, and grow the tight-edge tree with Dijkstra-like slack updates until
an augmenting path appears. The final `Σ u + Σ v` equals the optimum (LP duality), which is a free certificate.

## Minimum over many lines: Li Chao trees

Choosing the cheapest of many linear price plans `k·x + m` for a given `x`, or a DP whose transition is
`min_j (a_j·x_i + b_j)` (the **convex hull trick**), needs "lowest line at `x`" with lines arriving over time. A **Li
Chao tree** is a segment tree over the `x` domain where each node keeps the line that wins at its midpoint; inserting
a new line keeps the winner and pushes the loser into the one half where it can still win. Insert and query are both
`O(log C)`, online, with no ordering assumptions on slopes.

## Offline ranges: Mo's algorithm

Some range questions (distinct values, values appearing at least twice, mode frequency) have no mergeable summary,
so segment trees do not help. If all queries are known in advance, **Mo's algorithm** sorts them by
`(⌊l/√n⌋, r)` and moves a window `[l, r]` from one query to the next, adding or removing one element at a time with an
`O(1)` update to a frequency table. The window moves `O((n + q)√n)` steps in total. Alternating the `r` order between
blocks roughly halves the constant.

| Bottleneck                                  | Technique              | Cost                   |
| ------------------------------------------- | ---------------------- | ---------------------- |
| convolution of two sequences                | FFT / NTT              | `O(n log n)`           |
| path queries with updates on a tree         | heavy-light            | `O(log² n)` per query  |
| statistics over all tree paths              | centroid decomposition | `O(n log² n)`          |
| cheapest flow of a given amount             | min-cost flow (SSP)    | `O(F · E log V)`       |
| cheapest perfect assignment, dense          | Hungarian              | `O(n³)`                |
| lowest of many lines at a point             | Li Chao tree           | `O(log C)` per op      |
| non-mergeable range statistics, offline     | Mo's algorithm         | `O((n + q)√n)`         |

## In ML systems

Latency distributions of chained stages (convolution), the hottest link on a route in a cluster fabric (heavy-light),
how many host pairs are within a hop budget (centroid), cheapest data replication across regions with egress prices
(min-cost flow), placing jobs on nodes (assignment), choosing among compute pricing plans (Li Chao), and token
statistics inside many windows of a training stream (Mo).

## Exercises in this track

[The latency histogram of a two-stage pipeline](#/gym/algo/latency_convolution),
[The hottest link on a route through the fabric](#/gym/algo/path_max_hld),
[How many host pairs are within k hops?](#/gym/algo/close_pairs_centroid),
[Replicate a dataset at the least egress cost](#/gym/algo/cheapest_replication_flow),
[One training job per node at the least cost](#/gym/algo/job_assignment),
[The cheapest compute plan for any job size](#/gym/algo/cheapest_plan_lichao) and
[Which tokens repeat inside each window?](#/gym/algo/repeated_tokens_mo). The exercises are our own; the references
below are for the theory.

## Further reading

- CP-Algorithms: [FFT and NTT](https://cp-algorithms.com/algebra/fft.html),
  [heavy-light decomposition](https://cp-algorithms.com/graph/hld.html),
  [centroid decomposition](https://cp-algorithms.com/graph/centroid_decomposition.html) (and the
  [USACO Guide page](https://usaco.guide/plat/centroid)),
  [min-cost flow](https://cp-algorithms.com/graph/min_cost_flow.html),
  [Hungarian algorithm](https://cp-algorithms.com/graph/hungarian-algorithm.html),
  [Li Chao tree](https://cp-algorithms.com/geometry/convex_hull_trick.html) and
  [Mo's algorithm](https://cp-algorithms.com/data_structures/sqrt_decomposition.html#mos-algorithm).
- Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, chapter 30 (polynomials and the FFT).
- Kuhn, [The Hungarian method for the assignment problem](https://doi.org/10.1002/nav.3800020109), 1955.
- Robert Sedgewick and Kevin Wayne, *Algorithms*, 4th edition, section 6.4 (maxflow) as the base for min-cost flow:
  [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/), taught in
  [Algorithms, Part II](https://www.coursera.org/learn/algorithms-part2) on Coursera (Princeton).
