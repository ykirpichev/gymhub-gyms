#### The idea
A **segment tree** splits `[0, n)` in halves recursively and stores an aggregate per node; any range is the disjoint
union of `O(log n)` nodes. Point updates and range queries are `O(log n)`. A **range update** would naively touch every
leaf in the range, so **lazy propagation** defers it: a node fully inside the update gets its aggregates fixed at once
and a tag recording the pending work for its subtree.

```mermaid
flowchart TB
  r["[0,5] max 6 · sum 20"] --> a["[0,2] max 6 · sum 10"]
  r --> b["[3,5] max 6 · sum 10"]
  a --> a1["[0,1] max 4 · sum 4"]
  a --> a2["[2,2] 6"]
  b --> b1["[3,4] max 6 · sum 8"]
  b --> b2["[5,5] 2"]
  b1 --> c1["[3,3]"]
  b1 --> c2["[4,4]"]
```

The tree after the example's first two adds (`[0, 4, 6, 6, 2, 2]`). The add on `[2, 5]` touched only `[2,2]` and
`[3,5]`: node `[3,5]` took `+2` on its max, `+2·3` on its sum and a lazy tag `+2`, and its children were not visited.

For an "add" tag the composition is easy: `max` shifts by `x`, `sum` grows by `x · length`, and two pending adds
merge by addition. Other tag types need more care: "assign" overrides a pending add; "add + assign" together needs a
tag that is a small affine function.

#### A solution
```python
import sys


def solve(n, ops):
    size = 4 * n
    mx = [0] * size
    sm = [0] * size
    lz = [0] * size
    out = []

    def apply(i, lo, hi, x):
        mx[i] += x
        sm[i] += x * (hi - lo + 1)
        lz[i] += x

    def push(i, lo, mid, hi):
        if lz[i]:
            apply(2 * i, lo, mid, lz[i])
            apply(2 * i + 1, mid + 1, hi, lz[i])
            lz[i] = 0

    def update(i, lo, hi, l, r, x):
        if l <= lo and hi <= r:
            apply(i, lo, hi, x)
            return
        mid = (lo + hi) // 2
        push(i, lo, mid, hi)
        if l <= mid:
            update(2 * i, lo, mid, l, r, x)
        if r > mid:
            update(2 * i + 1, mid + 1, hi, l, r, x)
        mx[i] = max(mx[2 * i], mx[2 * i + 1])
        sm[i] = sm[2 * i] + sm[2 * i + 1]

    def query(i, lo, hi, l, r):                    # returns (max, sum) of [l, r] ∩ [lo, hi]
        if l <= lo and hi <= r:
            return mx[i], sm[i]
        mid = (lo + hi) // 2
        push(i, lo, mid, hi)
        if r <= mid:
            return query(2 * i, lo, mid, l, r)
        if l > mid:
            return query(2 * i + 1, mid + 1, hi, l, r)
        m1, s1 = query(2 * i, lo, mid, l, r)
        m2, s2 = query(2 * i + 1, mid + 1, hi, l, r)
        return (m1 if m1 > m2 else m2), s1 + s2

    for op in ops:
        if op[0] == "add":
            update(1, 0, n - 1, op[1], op[2], op[3])
        else:
            m, s = query(1, 0, n - 1, op[1], op[2])
            out.append(m if op[0] == "max" else s)
    return out
```

#### What it costs
`O(log n)` per operation (each level of the tree has at most 4 visited nodes) and `4n` slots per array. Python pays
heavily for function calls; an iterative bottom-up segment tree (size a power of two, leaves at `size + i`) is
2–3x faster but makes lazy tags harder to read. In C++ the recursive version handles `10^6` operations in well under a
second.

The pattern scales: segment trees over **coordinate-compressed** endpoints handle huge time ranges (book GPUs over
timestamps, not hours); "segment tree beats" support range `chmin`; and a segment tree over a sorted structure answers
"how many values below `x` in `[l, r]`" (next exercise, with persistence).

#### Pitfalls
- Forgetting to multiply the tag by the node's length when updating `sum`.
- Pulling (`mx[i] = max(children)`) without pushing first: the children are stale, and the node's own pending tag is
  lost.
- Leaving the tag on the node after pushing (applied twice), or pushing into children of a leaf (index out of range
  for `4n` arrays if you are not careful about `lo == hi`).
- Allocating `2n` slots for a recursive tree when `n` is not a power of two: the recursive layout can need up to `4n`.
