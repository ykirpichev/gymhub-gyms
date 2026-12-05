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
