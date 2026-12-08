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

#### What it costs
`O(n log n)` time and `O(n)` memory. A randomized alternative hashes points into a grid of cell size `√d` and runs in
expected `O(n)`; a sweep line with a balanced tree is `O(n log n)` too.

#### Pitfalls
- Comparing every pair in the strip instead of stopping once `Δy² ≥ d`: quadratic when all points share an x.
- Sorting the strip by `y` at every level: `O(n log² n)`, slower but still passes; merging is the clean way.
- Using floating-point square roots: compare squared distances in integers.
- A 32-bit squared distance in C++ or Rust.
