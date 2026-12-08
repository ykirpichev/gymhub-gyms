#### The idea
**Branch and bound** on a balanced binary space partition. The tree has depth `O(log n)` and building it with median
splits costs `O(n log n)` (or `O(n log² n)` with a sort per level). For random points a query visits `O(log n)` nodes on
average; the worst case is `O(√n)` for a 2-d tree. The same pruning idea powers k-nearest-neighbour search in vector
databases, where many dimensions make it weaker and approximate indexes (HNSW, IVF) take over.

```mermaid
flowchart TB
    A["split x = 5"] --> B["split y = 3 (left half)"]
    A --> C["split y = 6 (right half)"]
    B --> D["..."]
    C --> E["..."]
```

#### A solution
```python
def solve(points, queries):
    order = list(range(len(points)))

    def build(ids, depth):                     # node: (index, axis, left, right)
        if not ids:
            return None
        axis = depth % 2
        ids.sort(key=lambda i: points[i][axis])
        mid = len(ids) // 2
        return (ids[mid], axis, build(ids[:mid], depth + 1), build(ids[mid + 1:], depth + 1))

    root = build(order, 0)
    answers = []
    for qx, qy in queries:
        best = [float("inf"), -1]              # squared distance, index
        q = (qx, qy)
        stack = [root]
        while stack:
            node = stack.pop()
            if node is None:
                continue
            i, axis, left, right = node
            px, py = points[i]
            d = (px - qx) ** 2 + (py - qy) ** 2
            if d < best[0] or (d == best[0] and i < best[1]):
                best = [d, i]
            diff = q[axis] - points[i][axis]
            near, far = (left, right) if diff < 0 else (right, left)
            if diff * diff <= best[0]:
                stack.append(far)              # pushed first, so visited after the near side
            stack.append(near)
        answers.append(best[1])
    return answers
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// 2-d tree stored implicitly: the median of ids[lo, hi) sits at mid, its halves on either side.
struct KdTree {
    vector<long long> x, y;
    vector<int> ids;
    void build(int lo, int hi, int axis) {
        if (hi - lo <= 1) return;
        int mid = (lo + hi) / 2;
        nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi, [&](int a, int b) {
            return axis == 0 ? x[a] < x[b] : y[a] < y[b];
        });
        build(lo, mid, axis ^ 1);
        build(mid + 1, hi, axis ^ 1);
    }
    void search(int lo, int hi, int axis, long long qx, long long qy, long long& best, int& best_id) const {
        if (lo >= hi) return;
        int mid = (lo + hi) / 2, i = ids[mid];
        long long d = (x[i] - qx) * (x[i] - qx) + (y[i] - qy) * (y[i] - qy);
        if (d < best || (d == best && i < best_id)) best = d, best_id = i;
        long long diff = axis == 0 ? qx - x[i] : qy - y[i];
        if (diff < 0) {
            search(lo, mid, axis ^ 1, qx, qy, best, best_id);
            if (diff * diff <= best) search(mid + 1, hi, axis ^ 1, qx, qy, best, best_id);
        } else {
            search(mid + 1, hi, axis ^ 1, qx, qy, best, best_id);
            if (diff * diff <= best) search(lo, mid, axis ^ 1, qx, qy, best, best_id);
        }
    }
};

vector<int> solve(vector<vector<int>>& points, vector<vector<int>>& queries) {
    KdTree tree;
    int n = points.size();
    for (int i = 0; i < n; ++i) tree.x.push_back(points[i][0]), tree.y.push_back(points[i][1]), tree.ids.push_back(i);
    tree.build(0, n, 0);
    vector<int> out;
    for (auto& q : queries) {
        long long best = -1ULL >> 1;
        int best_id = -1;
        tree.search(0, n, 0, q[0], q[1], best, best_id);
        out.push_back(best_id);
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// 2-d tree stored implicitly: the median of ids[lo..hi] sits at mid, its halves on either side.
fn build(ids: &mut [usize], pts: &[(i64, i64)], axis: usize) {
    if ids.len() <= 1 {
        return;
    }
    let mid = ids.len() / 2;
    if axis == 0 {
        ids.select_nth_unstable_by_key(mid, |&i| pts[i].0);
    } else {
        ids.select_nth_unstable_by_key(mid, |&i| pts[i].1);
    }
    let (left, right) = ids.split_at_mut(mid);
    build(left, pts, axis ^ 1);
    build(&mut right[1..], pts, axis ^ 1);
}

fn search(ids: &[usize], pts: &[(i64, i64)], axis: usize, q: (i64, i64), best: &mut (i64, usize)) {
    if ids.is_empty() {
        return;
    }
    let mid = ids.len() / 2;
    let i = ids[mid];
    let (px, py) = pts[i];
    let d = (px - q.0) * (px - q.0) + (py - q.1) * (py - q.1);
    if (d, i) < *best {
        *best = (d, i);
    }
    let diff = if axis == 0 { q.0 - px } else { q.1 - py };
    let (near, far) = if diff < 0 { (&ids[..mid], &ids[mid + 1..]) } else { (&ids[mid + 1..], &ids[..mid]) };
    search(near, pts, axis ^ 1, q, best);
    if diff * diff <= best.0 {
        search(far, pts, axis ^ 1, q, best);
    }
}

pub fn solve(points: Vec<(i64, i64)>, queries: Vec<(i64, i64)>) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..points.len()).collect();
    build(&mut ids, &points, 0);
    queries
        .iter()
        .map(|&q| {
            let mut best = (i64::MAX, usize::MAX);
            search(&ids, &points, 0, q, &mut best);
            best.1
        })
        .collect()
}
```

</details>

#### What it costs
`O(n log² n)` to build with a sort per level (`O(n log n)` with linear-time median selection, the quickselect
exercise), `O(n)` memory, and typically `O(log n)` per query.

#### Pitfalls
- Pruning with `<` instead of `<=`: a node at exactly the same distance with a smaller index can sit on the far side.
- Exploring the far side before the near one: still correct, but much less pruning.
- Using floating-point distances: compare squared integers.
