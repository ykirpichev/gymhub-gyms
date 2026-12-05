# Hints for Fewest warm workers for a task DAG (path cover)

## Hint 1

Count: if a set of chains covers all `n` tasks and uses `e` edges in total, there are exactly `n - e` chains. So minimize chains by maximizing the edges you use.

## Hint 2

A set of edges forms disjoint chains exactly when every task has at most one chosen outgoing edge and at most one chosen incoming edge (no cycles can appear, the graph is a DAG). That is a matching between "out" copies and "in" copies of the tasks.

## Hint 3

Run Hopcroft-Karp on the bipartite graph `left = tasks, right = tasks, pair (u, v) for each edge`, and return `n - matching`. Kuhn's algorithm with a greedy start also works on most inputs, but its worst case is `O(V·E)`.
