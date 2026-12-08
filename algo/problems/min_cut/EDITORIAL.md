#### The idea
A cut `(S, T)` with `src ∈ S`, `dst ∈ T` costs the total capacity of edges from `S` to `T`. Every unit of flow must
cross from `S` to `T` at least once more than it crosses back, so **flow ≤ any cut**. After a maximum flow, let `S`
be the set of nodes reachable from `src` through edges with residual capacity left. Then:

- every edge leaving `S` is saturated (otherwise its head would be in `S`),
- every edge entering `S` carries 0 flow (otherwise its reverse residual edge would put its tail in `S`),

so the flow equals `cap(S, T)`: this cut is minimum, and that proves max-flow = min-cut.

```mermaid
flowchart LR
  subgraph S["S: reachable from src in the residual graph"]
    n0((0)) -- "4 (flow 3)" --> n1((1))
  end
  n0 == "2 (full)" ==> n2((2))
  n1 == "2 (full)" ==> n3((3))
  n1 == "1 (full)" ==> n2
  n2 -- "5 (flow 3)" --> n3
```

The example: max flow 5. In the residual graph `0 → 1` still has 1 unit, but everything out of `{0, 1}` is full, so
`S = {0, 1}` and the cut is the three thick links. Why is it the *smallest* source side? Take any minimum cut
`(S', T')`. Every edge leaving `S'` is saturated by every maximum flow, so no residual path ever leaves `S'`. Hence
`S ⊆ S'`. (Symmetrically, searching backwards from `dst` gives the largest source side.)

#### A solution
```python
from collections import deque


def solve(n, links, src, dst):
    to, cap, adj = [], [], [[] for _ in range(n)]
    for u, v, c in links:
        adj[u].append(len(to)); to.append(v); cap.append(c)
        adj[v].append(len(to)); to.append(u); cap.append(0)

    flow = 0
    while True:                                   # Dinic, as in the max flow exercise
        level = [-1] * n
        level[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for e in adj[u]:
                if cap[e] > 0 and level[to[e]] < 0:
                    level[to[e]] = level[u] + 1
                    queue.append(to[e])
        if level[dst] < 0:
            break
        it = [0] * n
        path, u = [], src
        while True:
            if u == dst:
                f = min(cap[e] for e in path)
                for e in path:
                    cap[e] -= f
                    cap[e ^ 1] += f
                flow += f
                path, u = [], src
                continue
            edges = adj[u]
            while it[u] < len(edges):
                e = edges[it[u]]
                if cap[e] > 0 and level[to[e]] == level[u] + 1:
                    break
                it[u] += 1
            if it[u] < len(edges):
                path.append(edges[it[u]])
                u = to[edges[it[u]]]
            else:
                if not path:
                    break
                level[u] = -1
                e = path.pop()
                u = to[e ^ 1]
                it[u] += 1

    # The last BFS stopped before reaching dst: its levels mark exactly the residual-reachable set S.
    in_s = [lv >= 0 for lv in level]
    cut = [i for i, (u, v, c) in enumerate(links) if in_s[u] and not in_s[v]]
    return {"cost": flow, "links": cut}
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

struct Cut {
    long long cost;
    vector<int> links;
};

// Dinic: BFS levels in the residual graph, then blocking flow with an iterative DFS that keeps a
// per-node edge pointer. Edge e and e ^ 1 are a link and its reverse.
struct Dinic {
    int n;
    vector<int> to, head_next, head;
    vector<long long> cap;
    vector<vector<int>> adj;
    vector<int> level;
    Dinic(int n) : n(n), adj(n), level(n) {}
    void add(int u, int v, long long c) {
        adj[u].push_back(to.size()), to.push_back(v), cap.push_back(c);
        adj[v].push_back(to.size()), to.push_back(u), cap.push_back(0);
    }
    bool bfs(int src, int dst) {
        fill(level.begin(), level.end(), -1);
        level[src] = 0;
        vector<int> queue{src};
        for (size_t h = 0; h < queue.size(); ++h)
            for (int e : adj[queue[h]])
                if (cap[e] > 0 && level[to[e]] < 0) level[to[e]] = level[queue[h]] + 1, queue.push_back(to[e]);
        return level[dst] >= 0;
    }
    long long run(int src, int dst) {
        long long flow = 0;
        while (bfs(src, dst)) {
            vector<int> it(n, 0), path;
            int u = src;
            while (true) {
                if (u == dst) {
                    long long f = cap[path[0]];
                    for (int e : path) f = min(f, cap[e]);
                    for (int e : path) cap[e] -= f, cap[e ^ 1] += f;
                    flow += f;
                    path.clear();
                    u = src;
                    continue;
                }
                while (it[u] < (int)adj[u].size()) {
                    int e = adj[u][it[u]];
                    if (cap[e] > 0 && level[to[e]] == level[u] + 1) break;
                    ++it[u];
                }
                if (it[u] < (int)adj[u].size()) {
                    path.push_back(adj[u][it[u]]);
                    u = to[path.back()];
                } else {
                    if (path.empty()) break;
                    level[u] = -1;  // dead end: never enter it again in this phase
                    int e = path.back();
                    path.pop_back();
                    u = to[e ^ 1];
                    ++it[u];
                }
            }
        }
        return flow;
    }
};

// Max flow = min cut. After the last phase, `level` marks what src still reaches in the residual
// graph: the cut is every link from that side to the other.
Cut solve(int n, vector<vector<int>>& links, int src, int dst) {
    Dinic dinic(n);
    for (auto& l : links) dinic.add(l[0], l[1], l[2]);
    Cut cut{dinic.run(src, dst), {}};
    for (int i = 0; i < (int)links.size(); ++i)
        if (dinic.level[links[i][0]] >= 0 && dinic.level[links[i][1]] < 0) cut.links.push_back(i);
    return cut;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
pub struct Cut {
    pub cost: i64,
    pub links: Vec<usize>,
}

// Dinic: BFS levels in the residual graph, then blocking flow with an iterative DFS that keeps a
// per-node edge pointer. Edge e and e ^ 1 are a link and its reverse.
struct Dinic {
    to: Vec<usize>,
    cap: Vec<i64>,
    adj: Vec<Vec<usize>>,
    level: Vec<i64>,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Dinic { to: Vec::new(), cap: Vec::new(), adj: vec![Vec::new(); n], level: vec![-1; n] }
    }

    fn add(&mut self, u: usize, v: usize, c: i64) {
        self.adj[u].push(self.to.len());
        self.to.push(v);
        self.cap.push(c);
        self.adj[v].push(self.to.len());
        self.to.push(u);
        self.cap.push(0);
    }

    fn bfs(&mut self, src: usize, dst: usize) -> bool {
        self.level.iter_mut().for_each(|l| *l = -1);
        self.level[src] = 0;
        let mut queue = vec![src];
        let mut h = 0;
        while h < queue.len() {
            let u = queue[h];
            h += 1;
            for &e in &self.adj[u] {
                let v = self.to[e];
                if self.cap[e] > 0 && self.level[v] < 0 {
                    self.level[v] = self.level[u] + 1;
                    queue.push(v);
                }
            }
        }
        self.level[dst] >= 0
    }

    fn run(&mut self, src: usize, dst: usize) -> i64 {
        let n = self.adj.len();
        let mut flow = 0;
        while self.bfs(src, dst) {
            let mut it = vec![0usize; n];
            let mut path: Vec<usize> = Vec::new();
            let mut u = src;
            loop {
                if u == dst {
                    let f = path.iter().map(|&e| self.cap[e]).min().unwrap();
                    for &e in &path {
                        self.cap[e] -= f;
                        self.cap[e ^ 1] += f;
                    }
                    flow += f;
                    path.clear();
                    u = src;
                    continue;
                }
                while it[u] < self.adj[u].len() {
                    let e = self.adj[u][it[u]];
                    if self.cap[e] > 0 && self.level[self.to[e]] == self.level[u] + 1 {
                        break;
                    }
                    it[u] += 1;
                }
                if it[u] < self.adj[u].len() {
                    let e = self.adj[u][it[u]];
                    path.push(e);
                    u = self.to[e];
                } else {
                    let e = match path.pop() {
                        Some(e) => e,
                        None => break,
                    };
                    self.level[u] = -1; // dead end: never enter it again in this phase
                    u = self.to[e ^ 1];
                    it[u] += 1;
                }
            }
        }
        flow
    }
}

// Max flow = min cut. After the last phase, `level` marks what src still reaches in the residual
// graph: the cut is every link from that side to the other.
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, src: usize, dst: usize) -> Cut {
    let mut dinic = Dinic::new(n);
    for &(u, v, c) in &links {
        dinic.add(u, v, c);
    }
    let cost = dinic.run(src, dst);
    let cut = (0..links.len()).filter(|&i| dinic.level[links[i].0] >= 0 && dinic.level[links[i].1] < 0).collect();
    Cut { cost, links: cut }
}
```

</details>

#### What it costs
One max flow plus `O(n + m)` for the final search. The last BFS of Dinic already *is* that search, so the cut comes
for free.

Min cut shows up wherever you split things into two camps at the least cost: image segmentation (pixels to foreground
or background), project selection (take a project only with its prerequisites, maximize profit), and finding the
weakest links of a network. For the global min cut of an undirected graph (no fixed `src`/`dst`), Stoer–Wagner or
Karger's randomized contraction avoid `n` separate flow computations.

#### Pitfalls
- Collecting "saturated edges" instead of edges leaving `S`: a saturated edge deep inside `T` is not part of the cut.
- Searching from `src` in the **original** graph, or along edges with flow instead of residual capacity.
- Listing edges that enter `S`: they cost nothing to keep, and cutting them is not needed.
- Searching backwards from `dst` gives a valid minimum cut too, but the one with the **largest** `S`.
