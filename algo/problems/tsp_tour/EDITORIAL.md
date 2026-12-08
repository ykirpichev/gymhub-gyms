#### The idea
**Held-Karp** is dynamic programming over subsets: `2^(n−1) · (n − 1)` states, each with `O(n)` choices of the
previous centre, for `O(2^n · n²)` time. At `n = 15` that is about 7 million steps, against 87 billion orders for
brute force. TSP is NP-hard, so nothing polynomial is known; exponential DP, branch and bound, and heuristics such as
2-opt are what practice uses.

```mermaid
flowchart LR
    A["best[S - {j}][i]"] -->|"+ dist[i][j]"| B["best[S][j]"]
    B --> C["answer = min best[all][j] + dist[j][0]"]
```

#### A solution
```python
def solve(dist):
    n = len(dist)
    if n == 1:
        return 0
    m = n - 1                                   # centres 1..n-1 are bits 0..m-1
    INF = float("inf")
    best = [[INF] * m for _ in range(1 << m)]
    for j in range(m):
        best[1 << j][j] = dist[0][j + 1]
    for mask in range(1, 1 << m):
        row = best[mask]
        for j in range(m):
            here = row[j]
            if here == INF:
                continue
            dj = dist[j + 1]
            for k in range(m):
                if not mask >> k & 1:
                    nxt = best[mask | 1 << k]
                    cost = here + dj[k + 1]
                    if cost < nxt[k]:
                        nxt[k] = cost
    full = best[(1 << m) - 1]
    return min(full[j] + dist[j + 1][0] for j in range(m))
```

<details><summary>The same in C++</summary>

```cpp
#include <climits>
#include <vector>
using namespace std;

// Held-Karp: best[mask][j] = shortest path from 0 through exactly the centres in mask, ending at j.
long long solve(vector<vector<int>>& dist) {
    int n = dist.size();
    if (n == 1) return 0;
    int m = n - 1;
    const long long INF = LLONG_MAX / 4;
    vector<vector<long long>> best(1 << m, vector<long long>(m, INF));
    for (int j = 0; j < m; ++j) best[1 << j][j] = dist[0][j + 1];
    for (int mask = 1; mask < (1 << m); ++mask)
        for (int j = 0; j < m; ++j) {
            long long here = best[mask][j];
            if (here >= INF) continue;
            for (int k = 0; k < m; ++k)
                if (!(mask >> k & 1)) {
                    long long cost = here + dist[j + 1][k + 1];
                    if (cost < best[mask | 1 << k][k]) best[mask | 1 << k][k] = cost;
                }
        }
    long long answer = INF;
    for (int j = 0; j < m; ++j) answer = min(answer, best[(1 << m) - 1][j] + dist[j + 1][0]);
    return answer;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Held-Karp: best[mask][j] = shortest path from 0 through exactly the centres in mask, ending at j.
pub fn solve(dist: Vec<Vec<i64>>) -> i64 {
    let n = dist.len();
    if n == 1 {
        return 0;
    }
    let m = n - 1;
    let inf = i64::MAX / 4;
    let mut best = vec![vec![inf; m]; 1 << m];
    for j in 0..m {
        best[1 << j][j] = dist[0][j + 1];
    }
    for mask in 1..(1usize << m) {
        for j in 0..m {
            let here = best[mask][j];
            if here >= inf {
                continue;
            }
            for k in 0..m {
                if mask >> k & 1 == 0 {
                    let cost = here + dist[j + 1][k + 1];
                    let slot = &mut best[mask | 1 << k][k];
                    if cost < *slot {
                        *slot = cost;
                    }
                }
            }
        }
    }
    (0..m).map(|j| best[(1 << m) - 1][j] + dist[j + 1][0]).min().unwrap()
}
```

</details>

#### What it costs
`O(2^n · n²)` time and `O(2^n · n)` memory: fine to about `n = 20` in a compiled language, hopeless beyond. The
version above pushes forward from each state instead of pulling into it, which skips unreachable states cheaply.

#### Pitfalls
- Using nearest neighbour as if it were exact: it fails on small asymmetric cases.
- Assuming `dist` is symmetric: travel times here may differ by direction.
- Forgetting the last leg back to centre `0`.
