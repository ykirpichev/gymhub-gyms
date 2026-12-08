#### The idea
**Floyd-Warshall** is a three-line dynamic program over the set of allowed intermediate services. Updating the table in
place is safe, because during round `k` the entries `dist[i][k]` and `dist[k][j]` cannot improve (a route to `k` gains
nothing by passing through `k`). It handles negative hops as long as no cycle is negative; `dist[i][i] < 0` is
exactly a negative cycle through `i`.

```mermaid
flowchart LR
    I["i"] -->|"dist[i][k]"| K["k"]
    K -->|"dist[k][j]"| J["j"]
    I -->|"dist[i][j]"| J
```

#### A solution
```python
def solve(n, edges):
    INF = float("inf")
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v, w in edges:
        if w < dist[u][v]:
            dist[u][v] = w
    for k in range(n):
        row_k = dist[k]
        for i in range(n):
            via = dist[i][k]
            if via != INF:
                dist[i] = [a if a <= via + b else via + b for a, b in zip(dist[i], row_k)]
        if any(dist[i][i] < 0 for i in range(n)):
            return []
    return [[None if d == INF else d for d in row] for row in dist]
```

<details><summary>The same in C++</summary>

```cpp
#include <optional>
#include <vector>
using namespace std;

// Floyd-Warshall, k outermost; stop as soon as the diagonal goes negative.
vector<vector<optional<long long>>> solve(int n, vector<vector<int>>& edges) {
    const long long INF = (long long)4e18;
    vector<vector<long long>> dist(n, vector<long long>(n, INF));
    for (int i = 0; i < n; ++i) dist[i][i] = 0;
    for (auto& e : edges) dist[e[0]][e[1]] = min(dist[e[0]][e[1]], (long long)e[2]);
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            if (dist[i][k] == INF) continue;
            for (int j = 0; j < n; ++j)
                if (dist[k][j] != INF && dist[i][k] + dist[k][j] < dist[i][j]) dist[i][j] = dist[i][k] + dist[k][j];
        }
        for (int i = 0; i < n; ++i)
            if (dist[i][i] < 0) return {};
    }
    vector<vector<optional<long long>>> out(n, vector<optional<long long>>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            if (dist[i][j] != INF) out[i][j] = dist[i][j];
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Floyd-Warshall, k outermost; stop as soon as the diagonal goes negative.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> Vec<Vec<Option<i64>>> {
    const INF: i64 = i64::MAX;
    let mut dist = vec![vec![INF; n]; n];
    for i in 0..n {
        dist[i][i] = 0;
    }
    for &(u, v, w) in &edges {
        dist[u][v] = dist[u][v].min(w);
    }
    for k in 0..n {
        let row_k = dist[k].clone();
        for i in 0..n {
            let via = dist[i][k];
            if via == INF {
                continue;
            }
            for j in 0..n {
                if row_k[j] != INF && via + row_k[j] < dist[i][j] {
                    dist[i][j] = via + row_k[j];
                }
            }
        }
        if (0..n).any(|i| dist[i][i] < 0) {
            return Vec::new();
        }
    }
    dist.into_iter()
        .map(|row| row.into_iter().map(|d| if d == INF { None } else { Some(d) }).collect())
        .collect()
}
```

</details>

#### What it costs
`O(n³)` time and `O(n²)` memory, whatever the number of hops. On a sparse mesh, `n` runs of Dijkstra after Johnson's
reweighting (the next exercise) cost `O(n · m log n)`, which is much less when `m` is close to `n`.

#### Pitfalls
- Putting the `k` loop inside: the recurrence then reads entries that are not yet final.
- Adding to `∞`, or to a C++ `LLONG_MAX` sentinel, and overflowing.
- Keeping the first of several parallel hops instead of the cheapest.
