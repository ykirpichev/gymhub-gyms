# Lesson: what depth-first search reveals

Breadth-first search answers "how far?". Depth-first search answers "how is this graph **built**?": where its cycles
are, which parts depend on each other, which single edge or node holds it together. All of that comes from two
numbers per node recorded during one DFS.

## The DFS tree and edge types

DFS from a root visits a neighbour, then that neighbour's neighbour, backtracking only when stuck. The edges it
follows to new nodes form the **DFS tree**. Every other edge is classified by where it points:

- **back edge**: to an ancestor that is still open (on the current path). Back edges are exactly what make cycles.
- **forward edge**: to a finished descendant (directed graphs only).
- **cross edge**: to a finished node in another branch (directed graphs only). In an **undirected** DFS there are no
  forward or cross edges: every non-tree edge joins a node and its ancestor.

```mermaid
flowchart TB
  a(("a · 0")) --> b(("b · 1"))
  b --> c(("c · 2"))
  c -. back .-> a
  b --> d(("d · 3"))
  a --> e(("e · 4"))
  e -. cross .-> d
```

The numbers are **discovery times** `index[v]`. Add `low[v]`: the smallest discovery time reachable from `v`'s
subtree by going down tree edges and then taking one back edge. `low[v] < index[v]` means "something under `v`
climbs above `v`".

## Four uses of `index` and `low`

1. **Strongly connected components** (directed). A node with `low[v] == index[v]` is the first node of its component;
   the component is everything above it on a stack of open nodes (Tarjan). Contracting each component gives the
   **condensation**, which is always a DAG.
2. **2-SAT.** Each "`a` or `b`" rule becomes two implications. The rules are satisfiable exactly when no variable
   shares a component with its negation, and the topological order of the components gives a valid assignment.
3. **Bridges** (undirected). Tree edge `p – c` is a bridge when `low[c] > index[p]`: nothing below `c` reaches back
   to `p` or above.
4. **Articulation points** (undirected). Non-root `p` is one when some child has `low[c] ≥ index[p]`; the root is
   one when it has two or more DFS children.

## DAGs: DP in topological order

When a directed graph has no cycles, its nodes have a **topological order** (reverse DFS finishing order, or Kahn's
in-degree queue), and any recurrence that pulls from predecessors can be evaluated in that order: path counts,
longest paths, earliest start times. On a general graph, run it on the condensation.

## Write it without recursion

A DFS on a path of 100,000 nodes is 100,000 frames deep, and Python's default limit is 1,000. Every exercise in this
track expects an **explicit stack** of `(node, next edge position)` frames. The trick is to do the "after the
recursive call returns" work (update the parent's `low`) at the moment you pop a frame.

## In ML systems

Service call graphs (which services must be deployed together: SCCs), configuration constraints with pairwise
conflicts (2-SAT), single points of failure in a cluster network (bridges and cut vertices), and counting or
enumerating the paths of a data pipeline before testing them.

## Exercises in this track

[Strongly connected services](#/gym/algo/strongly_connected), [Feature flag constraints](#/gym/algo/flag_constraints),
[Single points of failure](#/gym/algo/single_points_of_failure) and
[Counting routes through a pipeline DAG](#/gym/algo/dag_path_count).

## Further reading

- CP-Algorithms: [depth-first search](https://cp-algorithms.com/graph/depth-first-search.html),
  [strongly connected components](https://cp-algorithms.com/graph/strongly-connected-components.html),
  [2-SAT](https://cp-algorithms.com/graph/2SAT.html),
  [bridges](https://cp-algorithms.com/graph/bridge-searching.html) and
  [articulation points](https://cp-algorithms.com/graph/cutpoints.html).
- Robert Tarjan, [Depth-First Search and Linear Graph Algorithms](https://doi.org/10.1137/0201010), SIAM Journal on
  Computing, 1972: the paper that introduced low-links.
- Jeff Erickson, *Algorithms*, chapter 6 (depth-first search):
  [jeffe.cs.illinois.edu/teaching/algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/).
