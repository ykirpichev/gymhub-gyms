# Lesson: shortest paths beyond Dijkstra

Dijkstra answers "shortest paths from one source, weights `≥ 0`" in `O(m log n)`. This deep dive covers what it
cannot do: negative weights, all pairs at once, and the special case of a DAG, where no priority queue is needed.

## Why negative weights break Dijkstra

Dijkstra finalizes the closest unfinished node because any other route to it would go through a node that is already
farther away, and weights can only add. A negative edge later on can undo that: a route that looked longer becomes
shorter. If a **cycle** has negative total weight, "shortest" stops making sense at all for the nodes it can reach:
going around once more is always cheaper.

## Bellman-Ford

Relax every edge, `n − 1` times. After round `i`, each distance is at most the best path with `i` edges, and a
shortest path without cycles has at most `n − 1` edges. `O(n · m)`. Stop early when a round changes nothing; if round
`n` still changes something, a negative cycle is reachable from the source. It is dynamic programming over the
number of edges, and it is also how distance-vector routing protocols work: each router only talks to neighbours.

## Floyd-Warshall

All pairs at once: allow intermediate nodes `0, 1, ..., k` one at a time,
`d[i][j] = min(d[i][j], d[i][k] + d[k][j])`, with `k` in the outermost loop. `O(n³)` time, `O(n²)` memory, three
lines of code; negative edges are fine, and `d[i][i] < 0` reveals a negative cycle.

## Johnson's reweighting

On a sparse graph, `n` runs of Dijkstra (`O(n · m log n)`) beat `O(n³)`, but Dijkstra needs weights `≥ 0`. Give each
node a **potential** `h[v]` and use `w'(u, v) = w + h[u] − h[v]`. Along any path the potentials telescope, so every
`s → t` path shifts by the same `h[s] − h[t]` and shortest paths stay shortest. With `h` the distances from a virtual
node joined to every node by a `0` edge (one Bellman-Ford run), every `w'` is `≥ 0`. A* search uses the same idea with
a heuristic as the potential.

| Situation                                 | Tool                          | Cost                |
| ----------------------------------------- | ----------------------------- | ------------------- |
| one source, weights `≥ 0`                 | Dijkstra                      | `O(m log n)`        |
| one source, negative weights              | Bellman-Ford                  | `O(n · m)`          |
| a DAG, any weights                        | relax in topological order    | `O(n + m)`          |
| all pairs, dense or small                 | Floyd-Warshall                | `O(n³)`             |
| all pairs (or many sources), sparse       | Johnson: Bellman-Ford + Dijkstras | `O(n · m log n)` |

## Shortest paths in a DAG

When the graph has no cycles, relax edges in topological order: every node is final when you reach it. Grids where
you only move down are DAGs whose topological order is simply row order; **seam carving** (removing the least
important pixel path from an image) is exactly this.

```mermaid
flowchart LR
    A["negative weights?"] -->|"no"| B["Dijkstra"]
    A -->|"yes, one source"| C["Bellman-Ford"]
    A -->|"yes, all pairs"| D{"dense?"}
    D -->|"yes"| E["Floyd-Warshall"]
    D -->|"no"| F["Johnson"]
```

## In ML systems

Pricing routes with rebates or credits (negative edges), latency tables for service meshes, routing many requests
through a sparse network, and content-aware resizing of images and feature maps.

## Exercises in this track

[Region hops with rebates](#/gym/algo/bellman_ford),
[A latency table for the whole mesh](#/gym/algo/all_pairs_latency),
[Many route queries on a sparse mesh](#/gym/algo/johnson_paths) and
[Trim a feature map by one column](#/gym/algo/min_energy_seam).

## Further reading

- CP-Algorithms: [Bellman-Ford](https://cp-algorithms.com/graph/bellman_ford.html),
  [Floyd-Warshall](https://cp-algorithms.com/graph/all-pair-shortest-path-floyd-warshall.html).
- Tim Roughgarden, *Algorithms Illuminated*, part 4 (Bellman-Ford, Floyd-Warshall and Johnson as dynamic programming):
  [algorithmsilluminated.org](https://www.algorithmsilluminated.org/), taught in his
  [Algorithms Specialization](https://www.coursera.org/specializations/algorithms) on Coursera (Stanford).
- Robert Sedgewick and Kevin Wayne, *Algorithms*, 4th edition, section 4.4 (shortest paths, including DAGs and
  negative cycles): [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/), taught in
  [Algorithms, Part II](https://www.coursera.org/learn/algorithms-part2) on Coursera (Princeton).
- Avidan and Shamir, [Seam carving for content-aware image resizing](https://doi.org/10.1145/1276377.1276390)
  (SIGGRAPH 2007).
- The exercises here are our own, not those courses' assignments.
