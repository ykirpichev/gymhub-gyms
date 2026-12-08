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

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

struct Op {
    char kind;
    int l, r;
    long long x;
};

// A segment tree that keeps max and sum per node, with a lazy "add x to the whole range" tag that
// is pushed to the children only when a query or update goes below the node.
struct Tree {
    int n;
    vector<long long> mx, sm, lz;
    Tree(int n) : n(n), mx(4 * n, 0), sm(4 * n, 0), lz(4 * n, 0) {}
    void apply(int i, int lo, int hi, long long x) {
        mx[i] += x;
        sm[i] += x * (hi - lo + 1);
        lz[i] += x;
    }
    void push(int i, int lo, int mid, int hi) {
        if (lz[i]) {
            apply(2 * i, lo, mid, lz[i]);
            apply(2 * i + 1, mid + 1, hi, lz[i]);
            lz[i] = 0;
        }
    }
    void update(int i, int lo, int hi, int l, int r, long long x) {
        if (l <= lo && hi <= r) return apply(i, lo, hi, x);
        int mid = (lo + hi) / 2;
        push(i, lo, mid, hi);
        if (l <= mid) update(2 * i, lo, mid, l, r, x);
        if (r > mid) update(2 * i + 1, mid + 1, hi, l, r, x);
        mx[i] = max(mx[2 * i], mx[2 * i + 1]);
        sm[i] = sm[2 * i] + sm[2 * i + 1];
    }
    pair<long long, long long> query(int i, int lo, int hi, int l, int r) {
        if (l <= lo && hi <= r) return {mx[i], sm[i]};
        int mid = (lo + hi) / 2;
        push(i, lo, mid, hi);
        if (r <= mid) return query(2 * i, lo, mid, l, r);
        if (l > mid) return query(2 * i + 1, mid + 1, hi, l, r);
        auto [m1, s1] = query(2 * i, lo, mid, l, r);
        auto [m2, s2] = query(2 * i + 1, mid + 1, hi, l, r);
        return {max(m1, m2), s1 + s2};
    }
};

vector<long long> solve(int n, vector<Op>& ops) {
    Tree tree(n);
    vector<long long> out;
    for (const Op& op : ops) {
        if (op.kind == 'a') {
            tree.update(1, 0, n - 1, op.l, op.r, op.x);
        } else {
            auto [m, s] = tree.query(1, 0, n - 1, op.l, op.r);
            out.push_back(op.kind == 'm' ? m : s);
        }
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
pub enum Op {
    Add(usize, usize, i64),
    Max(usize, usize),
    Sum(usize, usize),
}

// A segment tree that keeps max and sum per node, with a lazy "add x to the whole range" tag that
// is pushed to the children only when a query or update goes below the node.
struct Tree {
    mx: Vec<i64>,
    sm: Vec<i64>,
    lz: Vec<i64>,
}

impl Tree {
    fn apply(&mut self, i: usize, lo: usize, hi: usize, x: i64) {
        self.mx[i] += x;
        self.sm[i] += x * (hi - lo + 1) as i64;
        self.lz[i] += x;
    }

    fn push(&mut self, i: usize, lo: usize, mid: usize, hi: usize) {
        let x = self.lz[i];
        if x != 0 {
            self.apply(2 * i, lo, mid, x);
            self.apply(2 * i + 1, mid + 1, hi, x);
            self.lz[i] = 0;
        }
    }

    fn update(&mut self, i: usize, lo: usize, hi: usize, l: usize, r: usize, x: i64) {
        if l <= lo && hi <= r {
            return self.apply(i, lo, hi, x);
        }
        let mid = (lo + hi) / 2;
        self.push(i, lo, mid, hi);
        if l <= mid {
            self.update(2 * i, lo, mid, l, r, x);
        }
        if r > mid {
            self.update(2 * i + 1, mid + 1, hi, l, r, x);
        }
        self.mx[i] = self.mx[2 * i].max(self.mx[2 * i + 1]);
        self.sm[i] = self.sm[2 * i] + self.sm[2 * i + 1];
    }

    fn query(&mut self, i: usize, lo: usize, hi: usize, l: usize, r: usize) -> (i64, i64) {
        if l <= lo && hi <= r {
            return (self.mx[i], self.sm[i]);
        }
        let mid = (lo + hi) / 2;
        self.push(i, lo, mid, hi);
        if r <= mid {
            return self.query(2 * i, lo, mid, l, r);
        }
        if l > mid {
            return self.query(2 * i + 1, mid + 1, hi, l, r);
        }
        let (m1, s1) = self.query(2 * i, lo, mid, l, r);
        let (m2, s2) = self.query(2 * i + 1, mid + 1, hi, l, r);
        (m1.max(m2), s1 + s2)
    }
}

pub fn solve(n: usize, ops: Vec<Op>) -> Vec<i64> {
    let mut tree = Tree { mx: vec![0; 4 * n], sm: vec![0; 4 * n], lz: vec![0; 4 * n] };
    let mut out = Vec::new();
    for op in ops {
        match op {
            Op::Add(l, r, x) => tree.update(1, 0, n - 1, l, r, x),
            Op::Max(l, r) => out.push(tree.query(1, 0, n - 1, l, r).0),
            Op::Sum(l, r) => out.push(tree.query(1, 0, n - 1, l, r).1),
        }
    }
    out
}
```

</details>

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
