#### The idea
A **matching** is a set of job–GPU pairs with no job or GPU used twice. Relative to a matching, an **augmenting path**
starts at a free job, alternates non-matching and matching edges, and ends at a free GPU. Flipping every edge on it
(matched ↔ unmatched) grows the matching by one. **Berge's theorem**: a matching is maximum exactly when no augmenting
path exists.

```mermaid
flowchart LR
  j1["job 1 (free)"] -- "fits" --> g0["GPU 0"]
  g0 == "runs" ==> j0["job 0"]
  j0 -- "fits" --> g1["GPU 1"]
  g1 == "runs" ==> j2["job 2"]
  j2 -- "fits" --> g2["GPU 2 (free)"]
```

Flipping this path moves job 2 to GPU 2, job 0 to GPU 1, and places job 1 on GPU 0: three placed instead of two.

**Hopcroft–Karp** does this in phases. A BFS from **all** free jobs labels every job with its distance in the
alternating graph and stops at the first layer that reaches a free GPU. A DFS then takes a maximal set of
vertex-disjoint shortest augmenting paths, following the layers. Each phase strictly lengthens the shortest
augmenting path, and after `√V` phases at most `√V` augmentations remain, so there are `O(√V)` phases of `O(E)` each.
It is Dinic's algorithm on the unit-capacity flow network `source → jobs → GPUs → sink`.

#### A solution
```python
from collections import deque


def solve(jobs, gpus, fits):
    adj = [[] for _ in range(jobs)]
    for j, g in fits:
        adj[j].append(g)
    gpu_of = [-1] * jobs
    job_of = [-1] * gpus
    for j in range(jobs):                         # greedy start: most jobs get placed here
        for g in adj[j]:
            if job_of[g] == -1:
                gpu_of[j], job_of[g] = g, j
                break
    INF = float("inf")
    while True:
        dist = [INF] * jobs                       # BFS layers over jobs
        queue = deque(j for j in range(jobs) if gpu_of[j] == -1)
        for j in queue:
            dist[j] = 0
        found = False
        while queue:
            j = queue.popleft()
            for g in adj[j]:
                k = job_of[g]
                if k == -1:
                    found = True                  # a free GPU at this depth
                elif dist[k] == INF:
                    dist[k] = dist[j] + 1
                    queue.append(k)
        if not found:
            break
        it = [0] * jobs
        for start in range(jobs):                 # DFS along the layers, explicit stack
            if gpu_of[start] != -1:
                continue
            stack = [start]
            while stack:
                j = stack[-1]
                if it[j] == len(adj[j]):
                    dist[j] = INF                 # dead end: never revisit in this phase
                    stack.pop()
                    continue
                g = adj[j][it[j]]
                it[j] += 1
                k = job_of[g]
                if k == -1:                       # free GPU: flip the whole path on the stack
                    for jj in stack:
                        gg = adj[jj][it[jj] - 1]  # the edge jj took: to the next job's GPU, or to the free one
                        gpu_of[jj], job_of[gg] = gg, jj
                    break
                if dist[k] == dist[j] + 1:
                    stack.append(k)
    return sum(1 for g in gpu_of if g != -1)
```

The flip works because each job on the stack takes GPU `adj[jj][it[jj] − 1]`, the edge it followed to the next job
(whose old GPU that was) or, for the last job, to the free GPU.

#### What it costs
`O(E·√V)` for Hopcroft–Karp; `O(V·E)` for Kuhn's one-path-at-a-time DFS, which is often fine in practice with a greedy
start. **König's theorem**: in a bipartite graph the maximum matching size equals the minimum vertex cover, which also
gives the maximum independent set (`V −` matching). With weights (a cost per job–GPU pair), the problem becomes the
assignment problem: Hungarian algorithm, `O(V³)`, or min-cost flow.

#### Pitfalls
- Stopping at a greedy matching: in the example it places 2 jobs where 3 fit, and it can be off by up to half.
- Forgetting the `visited`/`dist` reset in Kuhn's algorithm: each new search needs fresh marks, or it explores
  exponentially many paths.
- Recursion depth: an alternating path can visit every job.
- Duplicate pairs are harmless for the algorithm but must not be counted as separate placements.
