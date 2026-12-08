# Lesson: graph basics

Graphs model anything with connections: compute graphs, service calls, networks, dependencies, grids. Five tools
cover most first questions about them: breadth-first search, Dijkstra, topological order, union-find and minimum
spanning trees. Later tracks build on all five.

## Representing a graph

Use an **adjacency list**: `adj[u]` is the list of `(v, weight)` pairs leaving `u`. It takes `O(n + m)` memory and
lets you visit a node's neighbours in time proportional to their number. An adjacency matrix (`O(n²)`) only pays off
for dense graphs. Grids are graphs too: the neighbours of a cell are computed on the fly.

## Breadth-first search

BFS explores nodes in order of distance (number of edges) from a source, using a queue. The first time a node is
reached is along a shortest path. `O(n + m)`. Use `collections.deque`; `list.pop(0)` is `O(n)`.

## Dijkstra

With non-negative weights, the node with the smallest tentative distance is final. Keep tentative distances in a
heap; pop the smallest, skip it if it is stale (already finalized), relax its edges. `O(m log n)`. Negative weights
break the argument: use Bellman–Ford instead.

```mermaid
flowchart LR
  A["0 · d=0"] -- 1 --> B["2 · d=1"]
  A -- 4 --> C["1 · d=3"]
  B -- 2 --> C
  C -- 1 --> D["3 · d=4"]
```

Node 1 is first seen at distance 4, then improved to 3 through node 2: the heap returns it only once its distance is
final.

## Topological order and DAGs

In a directed acyclic graph, a topological order lists every node after all its predecessors. Kahn's algorithm keeps
in-degree counts and a queue of nodes whose in-degree is zero. If fewer than `n` nodes come out, there is a cycle.
Along a topological order, DP over the DAG is easy: the longest path (the critical path of a compute graph), the
number of paths, the earliest start times.

## Union-find and spanning trees

**Union-find** maintains groups under "merge these two groups" and "are these together?", in nearly `O(1)` with path
compression and union by size. **Kruskal's algorithm** sorts edges by weight and keeps each edge that joins two
different groups, which builds a minimum spanning tree. The **cut property** says why: the lightest edge across any
split of the nodes belongs to some minimum spanning tree.

**Prim's algorithm** uses the same property from the other side: grow one tree from any node and always add the
cheapest edge leaving it. With a heap that is `O(m log n)`, like Dijkstra with "edge weight" in place of "distance".
On a dense or complete graph (every pair of points is an edge) the array version is better: keep `best[v]`, the
cheapest edge from `v` into the tree, scan it for the minimum each round and update it through the new node, for
`O(n²)` time and no edge list at all. Union-find also answers "when does this grid first connect top to bottom?"
(percolation) by merging cells as they open, with two virtual nodes for the top and bottom rows.

| Question                                   | Tool                    | Cost            |
| ------------------------------------------ | ----------------------- | --------------- |
| fewest steps on an unweighted graph or grid | BFS                     | `O(n + m)`      |
| shortest paths, weights `≥ 0`              | Dijkstra with a heap    | `O(m log n)`    |
| order respecting dependencies, or a cycle  | Kahn's algorithm        | `O(n + m)`      |
| connectivity under merges                  | union-find              | `≈ O(1)` each   |
| cheapest way to connect everything         | Kruskal, or Prim        | `O(m log m)`, or `O(n²)` dense |

## In ML systems

Scheduling a compute graph (topological order, critical path), routing between datacenters (shortest paths),
clustering (single-linkage clustering is Kruskal stopped early), deduplicating near-identical records (union-find over
matching pairs), and build systems that rebuild only what depends on a change.

## Exercises in this track

[Shortest path in a grid](#/gym/algo/grid_shortest_path), [Dijkstra shortest paths](#/gym/algo/dijkstra),
[Course schedule](#/gym/algo/course_schedule), [Critical path of a compute graph](#/gym/algo/critical_path),
[Union-find](#/gym/algo/union_find), [When does the cold plate leak?](#/gym/algo/percolation_step),
[Minimum spanning tree](#/gym/algo/kruskal_mst), [Wire the racks (Prim's algorithm)](#/gym/algo/prim_mst) and
[Topic clusters as far apart as possible](#/gym/algo/max_spacing_clusters). The deep-dive tracks that follow go
further: divide and conquer, shortest paths with negative weights, DFS structure, flows and matching, and trees.

## Further reading

- CP-Algorithms: [breadth-first search](https://cp-algorithms.com/graph/breadth-first-search.html),
  [Dijkstra](https://cp-algorithms.com/graph/dijkstra.html),
  [topological sort](https://cp-algorithms.com/graph/topological-sort.html),
  [disjoint set union](https://cp-algorithms.com/data_structures/disjoint_set_union.html),
  [Kruskal's algorithm](https://cp-algorithms.com/graph/mst_kruskal.html).
- Jeff Erickson, *Algorithms*, chapters 5–8 (graphs, depth-first search, minimum spanning trees, shortest paths):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
- Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, part VI (graph algorithms).
- Two free online courses cover these topics in lectures: Tim Roughgarden's
  [Algorithms Specialization](https://www.coursera.org/specializations/algorithms) (Stanford; book: *Algorithms
  Illuminated*, [algorithmsilluminated.org](https://www.algorithmsilluminated.org/)) and Robert Sedgewick and Kevin
  Wayne's [Algorithms, Part I](https://www.coursera.org/learn/algorithms-part1) and
  [Part II](https://www.coursera.org/learn/algorithms-part2) (Princeton; book: *Algorithms*, 4th edition,
  [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/)). The exercises here are our own, not their assignments.
