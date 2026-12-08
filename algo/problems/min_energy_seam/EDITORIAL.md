#### The idea
This is a **shortest path in a DAG** whose topological order is simply row order, so one pass computes every
distance; no priority queue needed. The parents table turns distances into the path. Picking the cheapest next pixel
greedily from the top can walk into an expensive region that a slightly costlier first step would avoid.

```mermaid
flowchart TB
    A["dist[r-1][c-1]"] --> D["dist[r][c] = energy[r][c] + min(above three)"]
    B["dist[r-1][c]"] --> D
    C["dist[r-1][c+1]"] --> D
```

#### A solution
```python
def solve(energy):
    rows, cols = len(energy), len(energy[0])
    dist = list(energy[0])
    parent = []
    for r in range(1, rows):
        row = energy[r]
        new, came = [0] * cols, [0] * cols
        for c in range(cols):
            p = c
            if c > 0 and dist[c - 1] < dist[p]:
                p = c - 1
            if c + 1 < cols and dist[c + 1] < dist[p]:
                p = c + 1
            new[c] = row[c] + dist[p]
            came[c] = p
        dist = new
        parent.append(came)
    c = min(range(cols), key=dist.__getitem__)
    seam = [c]
    for came in reversed(parent):
        c = came[c]
        seam.append(c)
    return seam[::-1]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// Shortest path in a DAG whose order is the rows: dist per column, parent column per pixel, then walk back.
vector<int> solve(vector<vector<int>>& energy) {
    int rows = energy.size(), cols = energy[0].size();
    vector<long long> dist(energy[0].begin(), energy[0].end()), next(cols);
    vector<vector<int>> parent(rows, vector<int>(cols, 0));
    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int p = c;
            if (c > 0 && dist[c - 1] < dist[p]) p = c - 1;
            if (c + 1 < cols && dist[c + 1] < dist[p]) p = c + 1;
            next[c] = energy[r][c] + dist[p];
            parent[r][c] = p;
        }
        swap(dist, next);
    }
    int c = min_element(dist.begin(), dist.end()) - dist.begin();
    vector<int> seam(rows);
    for (int r = rows - 1; r >= 0; --r) {
        seam[r] = c;
        c = parent[r][c];
    }
    return seam;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Shortest path in a DAG whose order is the rows: dist per column, parent column per pixel, then walk back.
pub fn solve(energy: Vec<Vec<i64>>) -> Vec<usize> {
    let rows = energy.len();
    let cols = energy[0].len();
    let mut dist = energy[0].clone();
    let mut next = vec![0i64; cols];
    let mut parent = vec![vec![0usize; cols]; rows];
    for r in 1..rows {
        for c in 0..cols {
            let mut p = c;
            if c > 0 && dist[c - 1] < dist[p] {
                p = c - 1;
            }
            if c + 1 < cols && dist[c + 1] < dist[p] {
                p = c + 1;
            }
            next[c] = energy[r][c] + dist[p];
            parent[r][c] = p;
        }
        std::mem::swap(&mut dist, &mut next);
    }
    let mut c = (0..cols).min_by_key(|&c| dist[c]).unwrap();
    let mut seam = vec![0usize; rows];
    for r in (0..rows).rev() {
        seam[r] = c;
        c = parent[r][c];
    }
    seam
}
```

</details>

#### What it costs
`O(rows · cols)` time; `O(cols)` for the distances plus `O(rows · cols)` for the parents. Shrinking by `k` columns
repeats this `k` times, recomputing energy near the removed seam.

#### Pitfalls
- Walking greedily from the top: the cheap first pixel can lead to an expensive bottom.
- Reading `dist[c − 1]` or `dist[c + 1]` past the grid edge.
- Overwriting the distance row in place, so a pixel reads a neighbour's new value instead of the row above.
