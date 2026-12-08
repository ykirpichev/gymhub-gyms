#### The idea
A set of chains that covers every task once is the same as a set of chosen edges in which every task has **at most one
chosen out-edge and at most one chosen in-edge**: follow the chosen edges and you walk a chain; in a DAG they cannot
close into a cycle. A cover with `e` chosen edges has `n − e` chains. So minimize chains ⇔ maximize chosen edges ⇔
**maximum matching** in the split graph:

```mermaid
flowchart LR
  subgraph OUT["hands off (left)"]
    o0["0"]
    o1["1"]
    o2["2"]
    o3["3"]
  end
  subgraph IN["receives (right)"]
    i1["1"]
    i2["2"]
    i3["3"]
    i4["4"]
    i5["5"]
  end
  o0 == matched ==> i1
  o0 --> i2
  o1 == matched ==> i3
  o2 --> i3
  o2 == matched ==> i5
  o3 == matched ==> i4
```

Four matched edges, six tasks: `6 − 4 = 2` workers. Reading the matching back gives the chains: `0→1→3→4` and
`2→5`.

This is the vertex-disjoint path cover. If a worker could **skip over** tasks (any path, not just direct edges), first
take the transitive closure; then the answer is the size of the largest **antichain** (Dilworth's theorem), still via
matching.

#### A solution
```python
from collections import deque


def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    nxt = [-1] * n                                 # left u -> right v
    prv = [-1] * n                                 # right v -> left u
    for u in range(n):
        for v in adj[u]:
            if prv[v] == -1:
                nxt[u], prv[v] = v, u
                break
    INF = float("inf")
    while True:                                    # Hopcroft-Karp phases
        dist = [INF] * n
        queue = deque(u for u in range(n) if nxt[u] == -1)
        for u in queue:
            dist[u] = 0
        found = False
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                w = prv[v]
                if w == -1:
                    found = True
                elif dist[w] == INF:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        if not found:
            break
        it = [0] * n
        for start in range(n):
            if nxt[start] != -1:
                continue
            stack = [start]
            while stack:
                u = stack[-1]
                if it[u] == len(adj[u]):
                    dist[u] = INF
                    stack.pop()
                    continue
                v = adj[u][it[u]]
                it[u] += 1
                w = prv[v]
                if w == -1:
                    for x in stack:
                        y = adj[x][it[x] - 1]
                        nxt[x], prv[y] = y, x
                    break
                if dist[w] == dist[u] + 1:
                    stack.append(w)
    return n - sum(1 for v in nxt if v != -1)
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

// Minimum path cover of a DAG: split every task into an "out" copy and an "in" copy; each matched
// edge joins two tasks into one chain, so chains = n - maximum matching.
int solve(int n, vector<vector<int>>& edges) {
    vector<vector<int>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back(e[1]);
    return n - hopcroft_karp(n, n, adj);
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

// Minimum path cover of a DAG: split every task into an "out" copy and an "in" copy; each matched
// edge joins two tasks into one chain, so chains = n - maximum matching.
pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> usize {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
    }
    n - hopcroft_karp(n, &adj)
}
```

</details>

#### What it costs
`O(E·√V)` with Hopcroft–Karp. The reduction itself is linear.

The same split-node trick turns many "chains" questions into matching: the fewest vehicles to serve timed trips (an
edge when one vehicle can do trip `b` after trip `a`), the fewest pipeline replicas for a set of request streams, or
the minimum number of increasing sequences that partition a partial order.

#### Pitfalls
- Running the matching on the DAG itself instead of on the split bipartite graph: a node is then "used" once, not
  once as a sender and once as a receiver.
- Counting matched edges per task and returning the wrong side: the answer is `n − matching`, not the matching size.
- Taking the transitive closure when chains must follow direct edges: that answers a different question (and is
  `O(n³)` besides).
- Duplicate edges are harmless; they must not be matched twice.
