# Hints for Counting routes through a pipeline DAG

## Hint 1

Let `ways[v]` be the number of routes from `src` to `v`. Then `ways[src] = 1` and `ways[v]` is the sum of `ways[u]` over every edge `u -> v`. In what order must you compute these?

## Hint 2

In topological order: every edge goes from an earlier stage to a later one. Kahn's algorithm gives one: count in-degrees, start a queue with the stages of in-degree 0, and when you pop a stage, lower its successors' in-degrees.

## Hint 3

Instead of pulling from predecessors, push: when you pop `u`, add `ways[u]` to `ways[v]` for every edge `u -> v`. By the time `v` is popped, every predecessor has pushed. Take `% MOD` on every addition. A recursive DFS with memoization also works, but needs an explicit stack for deep graphs.
