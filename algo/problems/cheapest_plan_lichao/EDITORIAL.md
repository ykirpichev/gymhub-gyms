#### The idea
The **convex hull trick** speeds up DP transitions of the form `dp[i] = min over j (a[j]·x[i] + b[j])`: each `j` is a
line, each `i` a query. When slopes arrive sorted, a deque of hull lines works; when they don't, or inserts and
queries interleave, a **Li Chao tree** keeps it simple: `O(log C)` per operation, at most one line per node, `O(n)`
nodes created.

```mermaid
flowchart TB
    R["[-10^6, 10^6]: line best at 0"] --> L["[-10^6, 0]"]
    R --> Rt["[1, 10^6]"]
    L --> LL["..."]
```

#### A solution
```python
LO, HI = -10**6, 10**6


def solve(ops):
    line = [None]                  # node 0 is the root over [LO, HI]
    left, right = [0], [0]         # child indices (0: none yet)

    def value(f, x):
        return f[0] * x + f[1]

    out = []
    for op in ops:
        if op[0] == 0:             # insert y = k·x + m
            f, node, lo, hi = (op[1], op[2]), 0, LO, HI
            while True:
                g = line[node]
                if g is None:
                    line[node] = f
                    break
                mid = (lo + hi) // 2
                if value(f, mid) < value(g, mid):
                    line[node], f = f, g          # keep the winner at mid here, push the loser down
                    g = line[node]
                if lo == hi:
                    break
                if value(f, lo) < value(g, lo):   # the loser can only win on one side of mid
                    if not left[node]:
                        line.append(None); left.append(0); right.append(0)
                        left[node] = len(line) - 1
                    node, hi = left[node], mid
                elif value(f, hi) < value(g, hi):
                    if not right[node]:
                        line.append(None); left.append(0); right.append(0)
                        right[node] = len(line) - 1
                    node, lo = right[node], mid + 1
                else:
                    break
        else:                      # minimum at x over all lines so far
            x, node, lo, hi = op[1], 0, LO, HI
            best = None
            while node or best is None:
                g = line[node]
                if g is not None:
                    y = value(g, x)
                    best = y if best is None or y < best else best
                mid = (lo + hi) // 2
                if x <= mid:
                    node, hi = left[node], mid
                else:
                    node, lo = right[node], mid + 1
                if not node:
                    break
            out.append(best)
    return out
```

#### What it costs
`O(log C)` per insert and per query with `C = 2·10^6 + 1` (about 21 levels), `O(n)` memory. Offline, sorting the
queries and building the hull once costs `O(n log n)` too. Li Chao trees also take line segments (insert into
`O(log C)` nodes, `O(log² C)` each).

#### Pitfalls
- Keeping every line in every node: the tree degenerates to scanning all lines.
- Sending the losing line into both children: it can win on one side only.
- Midpoints of negative ranges with truncating division in C++ (`(lo + hi) / 2` rounds toward zero): use `lo + (hi − lo) / 2`.
- 32-bit arithmetic: `k·x` reaches 10¹², plus `m` up to 10¹².
