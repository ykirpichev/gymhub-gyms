#### The idea
Any minimum cut either separates the last two racks `s` and `t` of a phase, in which case the phase found one as good,
or it keeps them together, in which case merging them loses nothing. So the best phase cut over `n − 1` phases is the
global minimum. With an array for the "connection to the added set" each phase is `O(n²)`, for `O(n³)` total; a
heap makes it `O(nm + n² log n)` on sparse graphs.

Karger's contraction is the randomized cousin: one run is `O(n²)` but succeeds only with probability about `2/n²`,
so it needs many runs; Karger-Stein shares the early contractions between runs and gets `O(n² log³ n)`.

```mermaid
flowchart LR
    A["phase: order racks by tightest connection"] --> B["last rack t: cut(t) is a min s–t cut"]
    B --> C["best = min(best, cut(t))"]
    C --> D["merge t into s"]
    D --> A
```

#### A solution
```python
def solve(n, links):
    cap = [[0] * n for _ in range(n)]
    for u, v, w in links:
        if u != v:
            cap[u][v] += w
            cap[v][u] += w
    alive = list(range(n))
    best = float("inf")
    while len(alive) > 1:
        tight = {v: 0 for v in alive}        # connection of each outside rack to the added set
        prev = last = None
        while tight:
            v = max(tight, key=tight.get)
            weight = tight.pop(v)
            prev, last = last, v
            row = cap[v]
            for u in tight:
                tight[u] += row[u]
        best = min(best, weight)             # last rack alone against the rest
        for u in alive:                      # merge `last` into `prev`
            cap[prev][u] += cap[last][u]
            cap[u][prev] = cap[prev][u]
        cap[prev][prev] = 0
        alive.remove(last)
    return best
```

<details><summary>The same in C++</summary>

```cpp
#include <climits>
#include <vector>
using namespace std;

// Stoer-Wagner: n-1 phases of maximum-adjacency ordering; the last rack of a phase alone is a cut candidate,
// then it is merged into the second to last.
long long solve(int n, vector<vector<int>>& links) {
    vector<vector<long long>> cap(n, vector<long long>(n, 0));
    for (auto& l : links)
        if (l[0] != l[1]) cap[l[0]][l[1]] += l[2], cap[l[1]][l[0]] += l[2];
    vector<int> alive(n);
    for (int i = 0; i < n; ++i) alive[i] = i;
    long long best = LLONG_MAX;
    while (alive.size() > 1) {
        int m = alive.size();
        vector<long long> tight(m, 0);
        vector<char> added(m, 0);
        int prev = -1, last = -1;
        long long weight = 0;
        for (int round = 0; round < m; ++round) {
            int pick = -1;
            for (int i = 0; i < m; ++i)
                if (!added[i] && (pick == -1 || tight[i] > tight[pick])) pick = i;
            added[pick] = 1;
            weight = tight[pick];
            prev = last, last = pick;
            for (int i = 0; i < m; ++i)
                if (!added[i]) tight[i] += cap[alive[pick]][alive[i]];
        }
        best = min(best, weight);
        int s = alive[prev], t = alive[last];
        for (int u : alive) cap[s][u] += cap[t][u], cap[u][s] = cap[s][u];
        cap[s][s] = 0;
        alive.erase(alive.begin() + last);
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Stoer-Wagner: n-1 phases of maximum-adjacency ordering; the last rack of a phase alone is a cut candidate,
// then it is merged into the second to last.
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>) -> i64 {
    let mut cap = vec![vec![0i64; n]; n];
    for &(u, v, w) in &links {
        if u != v {
            cap[u][v] += w;
            cap[v][u] += w;
        }
    }
    let mut alive: Vec<usize> = (0..n).collect();
    let mut best = i64::MAX;
    while alive.len() > 1 {
        let m = alive.len();
        let mut tight = vec![0i64; m];
        let mut added = vec![false; m];
        let (mut prev, mut last, mut weight) = (0, 0, 0);
        for _ in 0..m {
            let mut pick = usize::MAX;
            for i in 0..m {
                if !added[i] && (pick == usize::MAX || tight[i] > tight[pick]) {
                    pick = i;
                }
            }
            added[pick] = true;
            weight = tight[pick];
            prev = last;
            last = pick;
            let row = &cap[alive[pick]];
            for i in 0..m {
                if !added[i] {
                    tight[i] += row[alive[i]];
                }
            }
        }
        best = best.min(weight);
        let (s, t) = (alive[prev], alive[last]);
        for &u in &alive {
            let merged = cap[s][u] + cap[t][u];
            cap[s][u] = merged;
            cap[u][s] = merged;
        }
        cap[s][s] = 0;
        alive.remove(last);
    }
    best
}
```

</details>

#### What it costs
`O(n³)` time and `O(n²)` memory. For comparison, `n − 1` max-flow computations from a fixed rack also find the global
minimum cut, at a much larger constant.

#### Pitfalls
- Running one s-t max flow: it finds the best cut separating two chosen racks, not the best cut overall.
- Running Karger's contraction a fixed small number of times: it is right only with some probability.
- Forgetting to add parallel links, or counting self-loops.
