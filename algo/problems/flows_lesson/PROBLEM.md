# Lesson: flows, cuts and matchings

Network flow is the most useful "big hammer" in algorithms: a surprising number of assignment, routing and
partition problems turn into "push as much as possible from `s` to `t`", and a single algorithm solves them all.

## Flow networks

A directed graph with a **capacity** on each edge, a source `s` and a sink `t`. A **flow** puts an amount on each edge,
at most its capacity, with "in = out" at every node except `s` and `t`. Its value is what leaves `s`.

The **residual graph** describes how a flow could change. An edge `u → v` with capacity `c` carrying `f` offers
`c − f` more in the forward direction, and `f` backwards (`v → u`), because sending flow back cancels flow already
sent. An **augmenting path** is an `s ⇝ t` path in the residual graph; pushing its bottleneck along it increases the
flow.

```mermaid
flowchart LR
  s((s)) -- "3/4" --> a((a))
  s -- "2/2" --> b((b))
  a -- "1/1" --> b
  a -- "2/2" --> t((t))
  b -- "3/5" --> t
```

Labels are `flow/capacity`. Every edge leaving `{s, a}` is full, so no augmenting path is left: the flow of 5 is
maximum.

## Max flow = min cut

A **cut** splits the nodes into `S ∋ s` and `T ∋ t`; its capacity is the total of edges from `S` to `T`. Every flow
must cross every cut, so `flow ≤ cut`. When no augmenting path is left, the nodes reachable from `s` in the residual
graph form a cut whose capacity equals the flow. Hence the **max-flow min-cut theorem**, and a recipe: the min cut
comes for free after max flow.

## Algorithms

- **Ford–Fulkerson**: augment along any path. Can be slow with large capacities.
- **Edmonds–Karp**: always the shortest path (BFS): `O(V·E²)`.
- **Dinic**: per phase, BFS levels, then a **blocking flow** along level-increasing edges with per-node edge
  pointers. `O(V²·E)` in general, `O(E·√V)` on unit-capacity graphs, and fast in practice.

## Matching and other reductions

A **bipartite matching** (jobs to machines, each used once) is max flow on `s → left → right → t` with unit
capacities. Dinic specialized to it is **Hopcroft–Karp**. Matching then solves other problems:

| Problem                                           | Reduction                                          |
| ------------------------------------------------- | -------------------------------------------------- |
| fewest chains covering a DAG (vertex-disjoint)    | `n −` matching on "out copy → in copy" of nodes     |
| minimum vertex cover in a bipartite graph         | = maximum matching (König's theorem)               |
| edge-disjoint paths between two nodes             | max flow with unit capacities                      |
| cheapest set of edges separating `s` from `t`     | min cut                                            |
| select projects with prerequisites for max profit | min cut on a profit/cost network                   |

## In ML systems

Bandwidth between clusters for checkpoint replication, placing jobs on compatible GPUs, the fewest workers for a task
DAG, isolating a compromised network segment, and, with costs on edges (min-cost flow), assigning requests to
replicas at least total latency.

## Exercises in this track

[Checkpoint replication bandwidth](#/gym/algo/max_flow), [Quarantine a compromised segment](#/gym/algo/min_cut),
[Placing jobs on compatible GPUs](#/gym/algo/gpu_job_matching) and
[Fewest warm workers for a task DAG](#/gym/algo/min_worker_chains).

## Further reading

- CP-Algorithms: [Edmonds–Karp and the max-flow min-cut theorem](https://cp-algorithms.com/graph/edmonds_karp.html),
  [Dinic's algorithm](https://cp-algorithms.com/graph/dinic.html),
  [Kuhn's matching algorithm](https://cp-algorithms.com/graph/kuhn_maximum_bipartite_matching.html) and
  [min-cost flow](https://cp-algorithms.com/graph/min_cost_flow.html).
- Jeff Erickson, *Algorithms*, chapters 10 and 11 (maximum flows and minimum cuts, applications of flows):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- Hopcroft and Karp, [An n^5/2 Algorithm for Maximum Matchings in Bipartite Graphs](https://doi.org/10.1137/0202019),
  SIAM Journal on Computing, 1973.
