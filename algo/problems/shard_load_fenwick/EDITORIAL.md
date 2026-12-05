#### The idea
A **Fenwick tree** (binary indexed tree) is a prefix-sum structure in a plain array. Index `i` (1-based) stores the
sum of the `lowbit(i) = i & −i` elements ending at `i`. Walking `i → i − lowbit(i)` covers a prefix in at most
`log₂ n` blocks; walking `i → i + lowbit(i)` visits every block that contains position `i`.

<figure class="diagram">
<svg viewBox="0 0 560 170" width="560" role="img" aria-label="Fenwick tree blocks for n = 8">
<text x="10" y="18" class="d-muted">tree[i] covers (i − lowbit(i), i]</text>
<rect x="30" y="135" width="60" height="22" class="d-box"/><text x="60" y="151" class="d-text" text-anchor="middle">1</text>
<rect x="30" y="105" width="120" height="22" class="d-a"/><text x="90" y="121" class="d-text" text-anchor="middle">2</text>
<rect x="150" y="135" width="60" height="22" class="d-box"/><text x="180" y="151" class="d-text" text-anchor="middle">3</text>
<rect x="30" y="75" width="240" height="22" class="d-b"/><text x="150" y="91" class="d-text" text-anchor="middle">4</text>
<rect x="270" y="135" width="60" height="22" class="d-box"/><text x="300" y="151" class="d-text" text-anchor="middle">5</text>
<rect x="270" y="105" width="120" height="22" class="d-a"/><text x="330" y="121" class="d-text" text-anchor="middle">6</text>
<rect x="390" y="135" width="60" height="22" class="d-box"/><text x="420" y="151" class="d-text" text-anchor="middle">7</text>
<rect x="30" y="45" width="480" height="22" class="d-c"/><text x="270" y="61" class="d-text" text-anchor="middle">8</text>
<text x="300" y="18" class="d-muted">prefix(7) = tree[7] + tree[6] + tree[4]</text>
</svg>
<figcaption>Each bar is one array slot. A prefix sum takes one bar per set bit of its length.</figcaption>
</figure>

**Finding the `k`-th token** descends the same implicit tree: try the largest block first; if all tokens in it are
fewer than `k`, skip past it and subtract. Because block `pos + step` covers exactly the elements after `pos` up to
`pos + step` (when `step` is below `lowbit(pos)`), each decision costs one array read.

#### A solution
```python
def solve(n, ops):
    tree = [0] * (n + 1)
    total = 0
    top = 1 << (n.bit_length() - 1)               # largest power of two <= n
    out = []
    for op in ops:
        kind = op[0]
        if kind == "add":
            i, d = op[1] + 1, op[2]
            total += d
            while i <= n:
                tree[i] += d
                i += i & -i
        elif kind == "sum":
            l, r = op[1], op[2] + 1
            s = 0
            while r > 0:
                s += tree[r]
                r -= r & -r
            while l > 0:
                s -= tree[l]
                l -= l & -l
            out.append(s)
        else:                                       # find
            k = op[1]
            if k > total:
                out.append(-1)
                continue
            pos, step = 0, top
            while step:
                nxt = pos + step
                if nxt <= n and tree[nxt] < k:
                    pos = nxt
                    k -= tree[nxt]
                step >>= 1
            out.append(pos)                         # 1-based pos shards hold < k tokens: answer is shard pos
    return out
```

#### What it costs
`O(log n)` per operation and `n + 1` integers of memory, with tiny constants. Variants worth knowing:

- **Range update, point query**: store differences; `add l..r d` becomes two point updates.
- **Range update, range query**: two Fenwick trees (`B1`, `B2`) with `prefix(i) = B1(i)·i − B2(i)`.
- **2D**: nest the loops, `O(log² n)` per operation.
- **Order statistics**: a Fenwick tree over value ranks plus the descent above is a compact sorted multiset; it also
  counts inversions (the inversion exercise).

A segment tree does all of this and more (min, max, lazy assignment) at a few times the cost.

#### Pitfalls
- Mixing 0-based shard numbers with the 1-based tree: index 0 makes `i & −i` zero and the loop never ends.
- Binary searching with `sum` calls for `find`: correct, but `O(log² n)`.
- The descent requires non-negative counts: with negative values, prefix sums are not monotone and "the smallest `i`
  with prefix `≥ k`" cannot be found greedily.
- Forgetting the `-1` case: the descent would return `n`, a shard that does not exist.
