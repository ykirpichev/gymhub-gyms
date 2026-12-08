#### The idea
Suffix trees answer many string questions in linear time once built: substring search in `O(m)`, longest repeated
substring (deepest internal node), number of distinct substrings (total edge length), and, with two strings glued
together, longest common substring. **Ukkonen's algorithm** makes the build linear with three tricks: "once a leaf,
always a leaf" (leaf ends are a global pointer), rule 3 stops a phase as soon as the next suffix is already implicitly
present, and suffix links plus the skip/count walk move the active point in amortised `O(1)`.

```mermaid
flowchart TB
    R(("root")) -->|"kernel"| K(("a and b"))
    K -->|"#fusedkernelop$"| L1["leaf from a"]
    K -->|"op$"| L2["leaf from b"]
```

A suffix automaton of `a` with `b` walked through it gives the same answer with less code; a suffix array of the
combined string with its LCP array does too.

#### A solution
```python
def solve(a, b):
    s = a + "#" + b + "$"                       # two unique end markers
    n = len(s)
    INF = n
    start, end, link, kids = [-1], [-1], [0], [{}]   # node 0 is the root

    def node(st, en):
        start.append(st); end.append(en); link.append(0); kids.append({})
        return len(start) - 1

    active, edge, length, remainder = 0, 0, 0, 0
    for pos, c in enumerate(s):
        remainder += 1
        last = 0                                 # internal node waiting for its suffix link
        while remainder:
            if length == 0:
                edge = pos
            nxt = kids[active].get(s[edge])
            if nxt is None:                      # rule 2: new leaf from the active node
                kids[active][s[edge]] = node(pos, INF)
                if last:
                    link[last] = active
                    last = 0
            else:
                span = min(end[nxt], pos + 1) - start[nxt]
                if length >= span:               # walk down: the active point passes this edge
                    edge += span
                    length -= span
                    active = nxt
                    continue
                if s[start[nxt] + length] == c:  # rule 3: already there; stop this phase
                    if last:
                        link[last] = active
                    length += 1
                    break
                split = node(start[nxt], start[nxt] + length)   # rule 2 with a split
                kids[active][s[edge]] = split
                kids[split][c] = node(pos, INF)
                start[nxt] += length
                kids[split][s[start[nxt]]] = nxt
                if last:
                    link[last] = split
                last = split
            remainder -= 1
            if active == 0 and length > 0:
                length -= 1
                edge = pos - remainder + 1
            elif active != 0:
                active = link[active]

    # string depth of every node; a leaf's suffix starts at n - depth
    sep = len(a)
    best = 0
    depth = [0] * len(start)
    order, stack = [], [0]
    while stack:
        v = stack.pop()
        order.append(v)
        for u in kids[v].values():
            depth[u] = depth[v] + min(end[u], n) - start[u]
            stack.append(u)
    side = [0] * len(start)                      # bit 1: has a suffix of a below, bit 2: of b
    for v in reversed(order):
        if not kids[v]:
            side[v] = 1 if n - depth[v] <= sep else 2
        else:
            for u in kids[v].values():
                side[v] |= side[u]
            if side[v] == 3 and depth[v] > best:
                best = depth[v]
    return best
```

#### What it costs
`O(n · σ)` time with dictionaries or arrays of children for an alphabet of `σ` letters (`O(n)` for a fixed alphabet),
`O(n)` nodes. The naive suffix trie is `O(n²)` nodes; building the tree by inserting suffixes one by one is `O(n²)`
time. Memory per node is the practical cost: real tools prefer suffix arrays for large texts.

#### Pitfalls
- Inserting every suffix from the root separately: quadratic.
- Forgetting the unique end markers, so some suffixes end inside an edge and have no leaf.
- Taking the deepest node with leaves from either string rather than from both.
- Counting the separator into the depth: a node whose label contains `#` has only one leaf, so it never has both sides.
