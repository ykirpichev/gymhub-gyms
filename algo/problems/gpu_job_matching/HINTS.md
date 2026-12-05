# Hints for Placing jobs on compatible GPUs (bipartite matching)

## Hint 1

Keep `gpu_of[j]` and `job_of[g]` (or -1). For each job in turn, try to find an augmenting path with a DFS: for each compatible GPU `g` not yet visited in this search, if `g` is free, or if `job_of[g]` can recursively find another GPU, assign `g` to this job. That is Kuhn's algorithm, `O(V·E)`.

## Hint 2

Hopcroft-Karp runs phases. A BFS from all free jobs at once labels jobs by their distance in the alternating graph and stops at the first layer that reaches a free GPU. Then a DFS from each free job finds vertex-disjoint augmenting paths that follow the layers exactly (`dist[next job] == dist[job] + 1`).

## Hint 3

There are only `O(√V)` phases, so the total is `O(E·√V)`. Write the DFS with an explicit stack (or keep it shallow): alternating paths can be thousands of jobs long. A greedy first pass that matches each job to any free GPU removes most of the work before the first phase.
