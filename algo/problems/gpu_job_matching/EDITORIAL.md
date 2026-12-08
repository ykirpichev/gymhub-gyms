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

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// Hopcroft-Karp: BFS layers from every free left node, then augment along layered paths with an
// iterative DFS (no recursion). O(E sqrt(V)).
static int hopcroft_karp(int left, int right, const vector<vector<int>>& adj) {
    vector<int> match_left(left, -1), match_right(right, -1);
    for (int u = 0; u < left; ++u)  // greedy start
        for (int v : adj[u])
            if (match_right[v] == -1) {
                match_left[u] = v, match_right[v] = u;
                break;
            }
    const int INF = 1 << 30;
    vector<int> dist(left), it(left), stack;
    while (true) {
        vector<int> queue;
        for (int u = 0; u < left; ++u) {
            dist[u] = match_left[u] == -1 ? 0 : INF;
            if (dist[u] == 0) queue.push_back(u);
        }
        bool found = false;
        for (size_t head = 0; head < queue.size(); ++head) {
            int u = queue[head];
            for (int v : adj[u]) {
                int w = match_right[v];
                if (w == -1) found = true;
                else if (dist[w] == INF) dist[w] = dist[u] + 1, queue.push_back(w);
            }
        }
        if (!found) break;
        fill(it.begin(), it.end(), 0);
        for (int start = 0; start < left; ++start) {
            if (match_left[start] != -1) continue;
            stack.assign(1, start);
            while (!stack.empty()) {
                int u = stack.back();
                if (it[u] == (int)adj[u].size()) {
                    dist[u] = INF;
                    stack.pop_back();
                    continue;
                }
                int v = adj[u][it[u]++];
                int w = match_right[v];
                if (w == -1) {  // flip the whole path on the stack
                    for (int x : stack) {
                        int y = adj[x][it[x] - 1];
                        match_left[x] = y, match_right[y] = x;
                    }
                    break;
                }
                if (dist[w] == dist[u] + 1) stack.push_back(w);
            }
        }
    }
    int size = 0;
    for (int v : match_left) size += v != -1;
    return size;
}

int solve(int jobs, int gpus, vector<vector<int>>& fits) {
    vector<vector<int>> adj(jobs);
    for (auto& f : fits) adj[f[0]].push_back(f[1]);
    return hopcroft_karp(jobs, gpus, adj);
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Hopcroft-Karp: BFS layers from every free left node, then augment along layered paths with an
// iterative DFS (no recursion). O(E sqrt(V)).
fn hopcroft_karp(right: usize, adj: &[Vec<usize>]) -> usize {
    const NONE: usize = usize::MAX;
    let left = adj.len();
    let mut match_left = vec![NONE; left];
    let mut match_right = vec![NONE; right];
    for u in 0..left {
        // greedy start
        if let Some(&v) = adj[u].iter().find(|&&v| match_right[v] == NONE) {
            match_left[u] = v;
            match_right[v] = u;
        }
    }
    let mut dist = vec![0usize; left];
    let mut it = vec![0usize; left];
    loop {
        let mut queue = Vec::new();
        for u in 0..left {
            dist[u] = if match_left[u] == NONE { 0 } else { NONE };
            if dist[u] == 0 {
                queue.push(u);
            }
        }
        let mut found = false;
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &v in &adj[u] {
                let w = match_right[v];
                if w == NONE {
                    found = true;
                } else if dist[w] == NONE {
                    dist[w] = dist[u] + 1;
                    queue.push(w);
                }
            }
        }
        if !found {
            break;
        }
        it.iter_mut().for_each(|x| *x = 0);
        for start in 0..left {
            if match_left[start] != NONE {
                continue;
            }
            let mut stack = vec![start];
            while let Some(&u) = stack.last() {
                if it[u] == adj[u].len() {
                    dist[u] = NONE;
                    stack.pop();
                    continue;
                }
                let v = adj[u][it[u]];
                it[u] += 1;
                let w = match_right[v];
                if w == NONE {
                    // flip the whole path on the stack
                    for &x in &stack {
                        let y = adj[x][it[x] - 1];
                        match_left[x] = y;
                        match_right[y] = x;
                    }
                    break;
                }
                if dist[w] != NONE && dist[w] == dist[u] + 1 {
                    stack.push(w);
                }
            }
        }
    }
    match_left.iter().filter(|&&v| v != NONE).count()
}

pub fn solve(jobs: usize, gpus: usize, fits: Vec<(usize, usize)>) -> usize {
    let mut adj = vec![Vec::new(); jobs];
    for &(j, g) in &fits {
        adj[j].push(g);
    }
    hopcroft_karp(gpus, &adj)
}
```

</details>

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
