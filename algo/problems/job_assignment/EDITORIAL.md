#### The idea
The assignment problem is a linear program whose dual has exactly these potentials, and the Hungarian algorithm keeps
the dual feasible while growing the primal (the matching). Each added row costs `O(n²)` with the `minv` array, so the
whole is `O(n³)`. It is also min-cost flow on a bipartite graph with unit capacities, which is how general solvers
see it.

```mermaid
flowchart LR
    A["add job i"] --> B["alternating search over tight pairs"]
    B -->|"stuck"| C["shift potentials by the least slack"]
    C --> B
    B -->|"free node found"| D["flip the path: one more job assigned"]
```

#### A solution
```python
def solve(cost):
    n = len(cost)
    INF = float("inf")
    u = [0] * (n + 1)                        # potentials of jobs (rows), 1-based
    v = [0] * (n + 1)                        # potentials of nodes (columns)
    match = [0] * (n + 1)                    # match[j]: the row assigned to column j (0: none)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        match[0] = i                         # add row i, grow alternating paths from it
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], INF, 0
            row = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):           # shift potentials so a new tight edge appears
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:                            # flip the alternating path
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    return sum(cost[match[j] - 1][j - 1] for j in range(1, n + 1))
```

<details><summary>The same in C++</summary>

```cpp
#include <climits>
#include <vector>
using namespace std;

// Hungarian algorithm with potentials, O(n^3) (1-based rows and columns; column 0 is a sentinel).
long long solve(vector<vector<long long>>& cost) {
    int n = cost.size();
    const long long INF = LLONG_MAX / 4;
    vector<long long> u(n + 1, 0), v(n + 1, 0), minv(n + 1);
    vector<int> match(n + 1, 0), way(n + 1, 0);
    vector<char> used(n + 1);
    for (int i = 1; i <= n; ++i) {
        match[0] = i;
        int j0 = 0;
        fill(minv.begin(), minv.end(), INF);
        fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            int i0 = match[j0], j1 = 0;
            long long delta = INF;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                long long cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if (cur < minv[j]) minv[j] = cur, way[j] = j0;
                if (minv[j] < delta) delta = minv[j], j1 = j;
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) u[match[j]] += delta, v[j] -= delta;
                else minv[j] -= delta;
            }
            j0 = j1;
        } while (match[j0] != 0);
        do {
            int j1 = way[j0];
            match[j0] = match[j1];
            j0 = j1;
        } while (j0);
    }
    long long total = 0;
    for (int j = 1; j <= n; ++j) total += cost[match[j] - 1][j - 1];
    return total;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Hungarian algorithm with potentials, O(n^3) (1-based rows and columns; column 0 is a sentinel).
pub fn solve(cost: Vec<Vec<i64>>) -> i64 {
    let n = cost.len();
    const INF: i64 = i64::MAX / 4;
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut matched = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        matched[0] = i;
        let mut j0 = 0;
        let mut minv = vec![INF; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = matched[j0];
            let mut delta = INF;
            let mut j1 = 0;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[matched[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if matched[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let j1 = way[j0];
            matched[j0] = matched[j1];
            j0 = j1;
        }
    }
    (1..=n).map(|j| cost[matched[j] - 1][j - 1]).sum()
}
```

</details>

#### What it costs
`O(n³)` time and `O(n)` extra memory. Min-cost flow solves it too, as does an auction algorithm (good in parallel); the
LP view gives the lower bound `Σ u + Σ v` for free.

#### Pitfalls
- Assigning each job its cheapest node greedily: conflicts make it suboptimal.
- Running the textbook `O(n⁴)` version (recomputing slacks from scratch each step): too slow at 300.
- Mixing 0-based and 1-based indices in the e-maxx formulation.
