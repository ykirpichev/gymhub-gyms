#### The idea
**Mo's algorithm** works whenever a window answer can be updated in `O(1)` (or `O(log n)`) per added or removed
element, and all queries are known in advance. The block sort bounds the pointer movement: `r` sweeps `n` per block
(`n / B` blocks), `l` moves at most `B` per query, so `O(n²/B + q·B)`, minimised at `B = n/√q`. Variants handle updates
(a third time dimension) and trees (on an Euler tour).

```mermaid
flowchart LR
    A["sort queries by (block of l, r)"] --> B["move window edges one step at a time"]
    B --> C["update counts and the answer in O(1)"]
    C --> D["store answer by original index"]
```

#### A solution
```python
def solve(tokens, queries):
    n, q = len(tokens), len(queries)
    block = max(1, int(n / max(1, q) ** 0.5))
    order = sorted(range(q), key=lambda i: (queries[i][0] // block,
                                            queries[i][1] if (queries[i][0] // block) % 2 == 0 else -queries[i][1]))
    count = [0] * (max(tokens) + 1 if tokens else 1)
    repeated = 0
    lo, hi = 0, -1                         # current window tokens[lo..hi]
    out = [0] * q
    for i in order:
        l, r = queries[i]
        while hi < r:
            hi += 1
            t = tokens[hi]
            count[t] += 1
            if count[t] == 2:
                repeated += 1
        while lo > l:
            lo -= 1
            t = tokens[lo]
            count[t] += 1
            if count[t] == 2:
                repeated += 1
        while hi > r:
            t = tokens[hi]
            if count[t] == 2:
                repeated -= 1
            count[t] -= 1
            hi -= 1
        while lo < l:
            t = tokens[lo]
            if count[t] == 2:
                repeated -= 1
            count[t] -= 1
            lo += 1
        out[i] = repeated
    return out
```

#### What it costs
`O((n + q)·√n)` time and `O(n + V)` memory for a vocabulary of `V` ids. This particular query also has an
`O((n + q) log n)` offline solution with a Fenwick tree (sweep `r`, track each token's second-to-last occurrence), but
Mo's works unchanged for counts like "exactly twice" or "sum of count²", where that trick does not.

#### Pitfalls
- Recomputing each window from scratch: `O(n · q)`.
- Sorting queries by `l` only: `r` jumps back and forth across the whole list.
- Shrinking before growing with `lo > hi` in between, which makes counts negative; grow first, then shrink.
- Returning answers in the sorted order instead of the original one.
