#### The idea
**Divide and conquer** whose combine step is linear thanks to geometry: inside the strip, a point has at most 7 other
strip points within `√d` above it, since more of them would force two points on the same side closer than `d`. So the
recurrence is `T(n) = 2T(n/2) + O(n)`, which is `O(n log n)` — the same as merge sort, which the y-merge literally is.

```mermaid
flowchart LR
    A["points sorted by x"] --> B["left half: d1"]
    A --> C["right half: d2"]
    B --> D["d = min(d1, d2)"]
    C --> D
    D --> E["strip: |x − x_mid| < √d, sorted by y; check a few neighbours each"]
```

#### A solution
```python
def solve(points):
    pts = sorted(map(tuple, points))

    def rec(lo, hi):                    # returns (best squared distance, pts[lo:hi] sorted by y)
        if hi - lo <= 3:
            part = pts[lo:hi]
            best = min(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                        for i, a in enumerate(part) for b in part[i + 1:]), default=float("inf"))
            return best, sorted(part, key=lambda p: p[1])
        mid = (lo + hi) // 2
        mid_x = pts[mid][0]
        d1, left = rec(lo, mid)
        d2, right = rec(mid, hi)
        best = min(d1, d2)
        merged, i, j = [], 0, 0
        while i < len(left) and j < len(right):
            if left[i][1] <= right[j][1]:
                merged.append(left[i]); i += 1
            else:
                merged.append(right[j]); j += 1
        merged += left[i:] + right[j:]
        strip = [p for p in merged if (p[0] - mid_x) ** 2 < best]
        for i, (x, y) in enumerate(strip):
            for x2, y2 in strip[i + 1:]:
                dy = y2 - y
                if dy * dy >= best:
                    break
                d = (x2 - x) ** 2 + dy * dy
                if d < best:
                    best = d
        return best, merged

    return rec(0, len(pts))[0]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <vector>
using namespace std;

// Divide and conquer: sort by x, recurse on halves, merge by y, check the strip around the split.
typedef pair<long long, long long> P;   // (x, y)

static long long sq(long long v) { return v * v; }

static long long rec(vector<P>& pts, vector<P>& buf, int lo, int hi) {
    if (hi - lo <= 3) {
        long long best = LLONG_MAX;
        for (int i = lo; i < hi; ++i)
            for (int j = i + 1; j < hi; ++j) best = min(best, sq(pts[i].first - pts[j].first) + sq(pts[i].second - pts[j].second));
        sort(pts.begin() + lo, pts.begin() + hi, [](const P& a, const P& b) { return a.second < b.second; });
        return best;
    }
    int mid = (lo + hi) / 2;
    long long mid_x = pts[mid].first;
    long long best = min(rec(pts, buf, lo, mid), rec(pts, buf, mid, hi));
    merge(pts.begin() + lo, pts.begin() + mid, pts.begin() + mid, pts.begin() + hi, buf.begin(),
          [](const P& a, const P& b) { return a.second < b.second; });
    copy(buf.begin(), buf.begin() + (hi - lo), pts.begin() + lo);
    int m = 0;
    for (int i = lo; i < hi; ++i)
        if (sq(pts[i].first - mid_x) < best) buf[m++] = pts[i];
    for (int i = 0; i < m; ++i)
        for (int j = i + 1; j < m && sq(buf[j].second - buf[i].second) < best; ++j)
            best = min(best, sq(buf[j].first - buf[i].first) + sq(buf[j].second - buf[i].second));
    return best;
}

long long solve(vector<vector<int>>& points) {
    vector<P> pts;
    for (auto& p : points) pts.push_back({p[0], p[1]});
    sort(pts.begin(), pts.end());
    vector<P> buf(pts.size());
    return rec(pts, buf, 0, pts.size());
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Divide and conquer: sort by x, recurse on halves, merge by y, check the strip around the split.
fn sq(v: i64) -> i64 {
    v * v
}

fn rec(pts: &mut [(i64, i64)], buf: &mut Vec<(i64, i64)>) -> i64 {
    let n = pts.len();
    if n <= 3 {
        let mut best = i64::MAX;
        for i in 0..n {
            for j in i + 1..n {
                best = best.min(sq(pts[i].0 - pts[j].0) + sq(pts[i].1 - pts[j].1));
            }
        }
        pts.sort_by_key(|p| p.1);
        return best;
    }
    let mid = n / 2;
    let mid_x = pts[mid].0;
    let mut best = rec(&mut pts[..mid], buf).min(rec(&mut pts[mid..], buf));
    buf.clear();
    let (mut i, mut j) = (0, mid);
    while i < mid && j < n {
        if pts[i].1 <= pts[j].1 {
            buf.push(pts[i]);
            i += 1;
        } else {
            buf.push(pts[j]);
            j += 1;
        }
    }
    buf.extend_from_slice(&pts[i..mid]);
    buf.extend_from_slice(&pts[j..n]);
    pts.copy_from_slice(buf);
    let strip: Vec<(i64, i64)> = pts.iter().cloned().filter(|p| sq(p.0 - mid_x) < best).collect();
    for i in 0..strip.len() {
        for j in i + 1..strip.len() {
            if sq(strip[j].1 - strip[i].1) >= best {
                break;
            }
            best = best.min(sq(strip[j].0 - strip[i].0) + sq(strip[j].1 - strip[i].1));
        }
    }
    best
}

pub fn solve(mut points: Vec<(i64, i64)>) -> i64 {
    points.sort();
    let mut buf = Vec::with_capacity(points.len());
    rec(&mut points, &mut buf)
}
```

</details>

#### What it costs
`O(n log n)` time and `O(n)` memory. A randomized alternative hashes points into a grid of cell size `√d` and runs in
expected `O(n)`; a sweep line with a balanced tree is `O(n log n)` too.

#### Pitfalls
- Comparing every pair in the strip instead of stopping once `Δy² ≥ d`: quadratic when all points share an x.
- Sorting the strip by `y` at every level: `O(n log² n)`, slower but still passes; merging is the clean way.
- Using floating-point square roots: compare squared distances in integers.
- A 32-bit squared distance in C++ or Rust.
