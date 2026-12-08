#### The idea
A **treap** is a tree that is a binary search tree by key and a heap by a random priority. For a given set of keys and
priorities the shape is unique, and it is the shape of a BST built by inserting keys in random order: expected depth
`O(log n)`. An **implicit treap** drops the stored key: a node's key is its position, `size(left subtree)` plus
whatever lies to the left of its ancestors. Then the tree represents a **sequence**, and two primitives do everything:

- `split(t, k) → (first k elements, the rest)`,
- `merge(a, b)`: every element of `a` before every element of `b`; the higher priority becomes the root.

```mermaid
flowchart LR
  A["sequence"] -- "split at l" --> B["[0, l)"]
  A -- "split at l" --> C["[l, end)"]
  C -- "split at r − l + 1" --> D["[l, r]: toggle rev, read total"]
  C -- "split at r − l + 1" --> E["(r, end)"]
  B --> F["merge(merge([0,l), [l,r]), (r,end))"]
  D --> F
  E --> F
```

**Lazy reversal**: reversing a subtree means swapping left and right children at every node in it. Instead of doing
it, set a `rev` flag on the subtree root, and push it one level down (swap that node's children, toggle the children's
flags) whenever split or merge needs to look inside. Sizes and sums do not change under reversal, so aggregates stay
valid.

#### A solution
```python
import random


def solve(tokens, ops):
    rng = random.Random(12345)
    val, pri, size, total, rev, left, right = [0], [0], [0], [0], [False], [0], [0]

    def new_node(v):
        val.append(v); pri.append(rng.random()); size.append(1); total.append(v)
        rev.append(False); left.append(0); right.append(0)
        return len(val) - 1

    def pull(t):
        l, r = left[t], right[t]
        size[t] = size[l] + size[r] + 1
        total[t] = total[l] + total[r] + val[t]

    def push(t):
        if rev[t]:
            left[t], right[t] = right[t], left[t]
            for c in (left[t], right[t]):
                if c:
                    rev[c] = not rev[c]
            rev[t] = False

    def split(t, k):                               # (first k elements, the rest)
        if not t:
            return 0, 0
        push(t)
        if size[left[t]] >= k:
            a, b = split(left[t], k)
            left[t] = b
            pull(t)
            return a, t
        a, b = split(right[t], k - size[left[t]] - 1)
        right[t] = a
        pull(t)
        return t, b

    def merge(a, b):
        if not a or not b:
            return a or b
        if pri[a] > pri[b]:
            push(a)
            right[a] = merge(right[a], b)
            pull(a)
            return a
        push(b)
        left[b] = merge(a, left[b])
        pull(b)
        return b

    root = 0
    for v in tokens:
        root = merge(root, new_node(v))

    out = []
    for op in ops:
        kind = op[0]
        if kind == "insert":
            a, b = split(root, op[1])
            root = merge(merge(a, new_node(op[2])), b)
        elif kind == "erase":
            a, b = split(root, op[1])
            _, c = split(b, 1)
            root = merge(a, c)
        else:
            l, r = op[1], op[2]
            a, b = split(root, l)
            mid, c = split(b, r - l + 1)
            if kind == "reverse":
                rev[mid] = not rev[mid]
            else:
                out.append(total[mid])
            root = merge(merge(a, mid), c)
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <random>
#include <utility>
#include <vector>
using namespace std;

struct Op {
    char kind;
    int a;
    long long b;
};

// An implicit treap: the key of a node is its position (the size of what is left of it), so
// split(t, k) cuts the sequence after k items. Reversal is a lazy flag swapped into children.
struct Treap {
    vector<int> l{0}, r{0}, size{0};
    vector<unsigned> prio{0};
    vector<long long> val{0}, sum{0};
    vector<char> flip{0};
    mt19937 rng{12345};

    int make(long long v) {
        l.push_back(0), r.push_back(0), size.push_back(1), prio.push_back(rng());
        val.push_back(v), sum.push_back(v), flip.push_back(0);
        return val.size() - 1;
    }
    void pull(int t) {
        size[t] = 1 + size[l[t]] + size[r[t]];
        sum[t] = val[t] + sum[l[t]] + sum[r[t]];
    }
    void push(int t) {
        if (t && flip[t]) {
            swap(l[t], r[t]);
            if (l[t]) flip[l[t]] ^= 1;
            if (r[t]) flip[r[t]] ^= 1;
            flip[t] = 0;
        }
    }
    pair<int, int> split(int t, int k) {  // first k items, the rest
        if (!t) return {0, 0};
        push(t);
        if (size[l[t]] >= k) {
            auto [a, b] = split(l[t], k);
            l[t] = b;
            pull(t);
            return {a, t};
        }
        auto [a, b] = split(r[t], k - size[l[t]] - 1);
        r[t] = a;
        pull(t);
        return {t, b};
    }
    int merge(int a, int b) {
        if (!a || !b) return a ? a : b;
        if (prio[a] > prio[b]) {
            push(a);
            r[a] = merge(r[a], b);
            pull(a);
            return a;
        }
        push(b);
        l[b] = merge(a, l[b]);
        pull(b);
        return b;
    }
};

vector<long long> solve(vector<int>& tokens, vector<Op>& ops) {
    Treap tr;
    int root = 0;
    for (int v : tokens) root = tr.merge(root, tr.make(v));
    vector<long long> out;
    for (const Op& op : ops) {
        if (op.kind == 'i') {
            auto [a, b] = tr.split(root, op.a);
            root = tr.merge(tr.merge(a, tr.make(op.b)), b);
        } else if (op.kind == 'e') {
            auto [a, rest] = tr.split(root, op.a);
            auto [mid, b] = tr.split(rest, 1);
            root = tr.merge(a, b);
        } else {
            auto [a, rest] = tr.split(root, op.a);
            auto [mid, b] = tr.split(rest, op.b - op.a + 1);
            if (op.kind == 'r') tr.flip[mid] ^= 1;
            else out.push_back(tr.sum[mid]);
            root = tr.merge(tr.merge(a, mid), b);
        }
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
pub enum Op {
    Insert(usize, i64),
    Erase(usize),
    Reverse(usize, usize),
    Sum(usize, usize),
}

// An implicit treap: the key of a node is its position (the size of what is left of it), so
// split(t, k) cuts the sequence after k items. Reversal is a lazy flag swapped into children.
// Node 0 is the empty tree.
struct Treap {
    l: Vec<usize>,
    r: Vec<usize>,
    size: Vec<usize>,
    prio: Vec<u64>,
    val: Vec<i64>,
    sum: Vec<i64>,
    flip: Vec<bool>,
    seed: u64,
}

impl Treap {
    fn new() -> Self {
        Treap { l: vec![0], r: vec![0], size: vec![0], prio: vec![0], val: vec![0], sum: vec![0], flip: vec![false], seed: 88172645463325252 }
    }

    fn make(&mut self, v: i64) -> usize {
        // xorshift64 for priorities
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.l.push(0);
        self.r.push(0);
        self.size.push(1);
        self.prio.push(self.seed);
        self.val.push(v);
        self.sum.push(v);
        self.flip.push(false);
        self.val.len() - 1
    }

    fn pull(&mut self, t: usize) {
        self.size[t] = 1 + self.size[self.l[t]] + self.size[self.r[t]];
        self.sum[t] = self.val[t] + self.sum[self.l[t]] + self.sum[self.r[t]];
    }

    fn push(&mut self, t: usize) {
        if t != 0 && self.flip[t] {
            let (a, b) = (self.l[t], self.r[t]);
            self.l[t] = b;
            self.r[t] = a;
            if a != 0 { self.flip[a] ^= true; }
            if b != 0 { self.flip[b] ^= true; }
            self.flip[t] = false;
        }
    }

    // (first k items, the rest)
    fn split(&mut self, t: usize, k: usize) -> (usize, usize) {
        if t == 0 {
            return (0, 0);
        }
        self.push(t);
        let left_size = self.size[self.l[t]];
        if left_size >= k {
            let (a, b) = self.split(self.l[t], k);
            self.l[t] = b;
            self.pull(t);
            (a, t)
        } else {
            let (a, b) = self.split(self.r[t], k - left_size - 1);
            self.r[t] = a;
            self.pull(t);
            (t, b)
        }
    }

    fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == 0 || b == 0 {
            return a + b;
        }
        if self.prio[a] > self.prio[b] {
            self.push(a);
            let m = self.merge(self.r[a], b);
            self.r[a] = m;
            self.pull(a);
            a
        } else {
            self.push(b);
            let m = self.merge(a, self.l[b]);
            self.l[b] = m;
            self.pull(b);
            b
        }
    }
}

pub fn solve(tokens: Vec<i64>, ops: Vec<Op>) -> Vec<i64> {
    let mut tr = Treap::new();
    let mut root = 0;
    for v in tokens {
        let node = tr.make(v);
        root = tr.merge(root, node);
    }
    let mut out = Vec::new();
    for op in ops {
        match op {
            Op::Insert(pos, v) => {
                let (a, b) = tr.split(root, pos);
                let node = tr.make(v);
                let left = tr.merge(a, node);
                root = tr.merge(left, b);
            }
            Op::Erase(pos) => {
                let (a, rest) = tr.split(root, pos);
                let (_, b) = tr.split(rest, 1);
                root = tr.merge(a, b);
            }
            Op::Reverse(l, r) | Op::Sum(l, r) => {
                let (a, rest) = tr.split(root, l);
                let (mid, b) = tr.split(rest, r - l + 1);
                if let Op::Reverse(..) = op {
                    tr.flip[mid] ^= true;
                } else {
                    out.push(tr.sum[mid]);
                }
                let left = tr.merge(a, mid);
                root = tr.merge(left, b);
            }
        }
    }
    out
}
```

</details>

#### What it costs
`O(log n)` expected per operation, with a constant of a few dozen function calls. That constant matters in Python:
for tens of thousands of edits a plain `list` with slice assignment (`a[l:r+1] = a[l:r+1][::-1]`, `insert`, `pop`) is
`O(n)` per operation but moves memory at C speed and is competitive. At millions of tokens, or in C++, the treap wins
by orders of magnitude. Learn the treap for what it can express: cut and paste of whole ranges (`split` twice,
`merge` in another order), range aggregates under edits, persistent sequences (path-copy `split` and `merge`), and an
ordered set with rank queries when keyed explicitly.

Other ways to get there: a **rope** (balanced tree of string chunks, used by text editors), **sqrt decomposition**
(blocks of about `√n` tokens, rebuilt periodically), and splay trees.

#### Pitfalls
- Reading `left[t]`/`right[t]` before pushing `t`'s flag: the children are the wrong way round.
- Toggling the flag on a node **and** swapping its children when setting it: then the push swaps them back. Pick one
  convention (here: the flag means "children not yet swapped").
- Forgetting `pull` after changing children: sizes go stale and positions drift.
- Using node 0 as a real node: it must stay the empty tree with `size 0` and `total 0`.
