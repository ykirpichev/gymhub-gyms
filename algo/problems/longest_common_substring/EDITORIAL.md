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

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <array>
#include <string>
#include <vector>
using namespace std;

// Ukkonen's online suffix tree of a + '#' + b + '$', then the deepest node with leaves from both strings.
int solve(string& a, string& b) {
    string s = a + "#" + b + "$";
    int n = s.size(), INF = n;
    auto code = [](char c) { return c == '#' ? 26 : c == '$' ? 27 : c - 'a'; };
    vector<int> start = {-1}, end = {-1}, link = {0};
    vector<array<int, 28>> kids(1);
    kids[0].fill(-1);
    auto node = [&](int st, int en) {
        start.push_back(st), end.push_back(en), link.push_back(0);
        kids.emplace_back();
        kids.back().fill(-1);
        return (int)start.size() - 1;
    };
    int active = 0, edge = 0, length = 0, remainder = 0;
    for (int pos = 0; pos < n; ++pos) {
        int c = code(s[pos]);
        ++remainder;
        int last = 0;
        while (remainder) {
            if (length == 0) edge = pos;
            int e = code(s[edge]), nxt = kids[active][e];
            if (nxt == -1) {
                int leaf = node(pos, INF);
                kids[active][e] = leaf;
                if (last) link[last] = active, last = 0;
            } else {
                int span = min(end[nxt], pos + 1) - start[nxt];
                if (length >= span) {
                    edge += span, length -= span, active = nxt;
                    continue;
                }
                if (code(s[start[nxt] + length]) == c) {
                    if (last) link[last] = active;
                    ++length;
                    break;
                }
                int split = node(start[nxt], start[nxt] + length);
                kids[active][e] = split;
                int leaf = node(pos, INF);
                kids[split][c] = leaf;
                start[nxt] += length;
                kids[split][code(s[start[nxt]])] = nxt;
                if (last) link[last] = split;
                last = split;
            }
            --remainder;
            if (active == 0 && length > 0) --length, edge = pos - remainder + 1;
            else if (active != 0) active = link[active];
        }
    }
    int m = start.size(), sep = a.size(), best = 0;
    vector<int> depth(m, 0), order, stack = {0}, side(m, 0);
    while (!stack.empty()) {
        int v = stack.back();
        stack.pop_back();
        order.push_back(v);
        for (int u : kids[v])
            if (u != -1) depth[u] = depth[v] + min(end[u], n) - start[u], stack.push_back(u);
    }
    for (int i = m - 1; i >= 0; --i) {
        int v = order[i];
        bool leaf = true;
        for (int u : kids[v])
            if (u != -1) leaf = false, side[v] |= side[u];
        if (leaf) side[v] = n - depth[v] <= sep ? 1 : 2;
        else if (side[v] == 3) best = max(best, depth[v]);
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Ukkonen's online suffix tree of a + '#' + b + '$', then the deepest node with leaves from both strings.
const NONE: usize = usize::MAX;

fn code(c: u8) -> usize {
    match c {
        b'#' => 26,
        b'$' => 27,
        _ => (c - b'a') as usize,
    }
}

pub fn solve(a: String, b: String) -> usize {
    let mut text = a.clone().into_bytes();
    text.push(b'#');
    text.extend_from_slice(b.as_bytes());
    text.push(b'$');
    let s = text;
    let n = s.len();
    let mut start = vec![0usize];
    let mut end = vec![0usize];
    let mut link = vec![0usize];
    let mut kids: Vec<[usize; 28]> = vec![[NONE; 28]];
    let (mut active, mut edge, mut length, mut remainder) = (0usize, 0usize, 0usize, 0usize);
    for pos in 0..n {
        let c = code(s[pos]);
        remainder += 1;
        let mut last = 0usize;
        while remainder > 0 {
            if length == 0 {
                edge = pos;
            }
            let e = code(s[edge]);
            let nxt = kids[active][e];
            if nxt == NONE {
                start.push(pos);
                end.push(n);
                link.push(0);
                kids.push([NONE; 28]);
                kids[active][e] = start.len() - 1;
                if last != 0 {
                    link[last] = active;
                    last = 0;
                }
            } else {
                let span = end[nxt].min(pos + 1) - start[nxt];
                if length >= span {
                    edge += span;
                    length -= span;
                    active = nxt;
                    continue;
                }
                if code(s[start[nxt] + length]) == c {
                    if last != 0 {
                        link[last] = active;
                    }
                    length += 1;
                    break;
                }
                start.push(start[nxt]);
                end.push(start[nxt] + length);
                link.push(0);
                kids.push([NONE; 28]);
                let split = start.len() - 1;
                kids[active][e] = split;
                start.push(pos);
                end.push(n);
                link.push(0);
                kids.push([NONE; 28]);
                let leaf = start.len() - 1;
                kids[split][c] = leaf;
                start[nxt] += length;
                let first = code(s[start[nxt]]);
                kids[split][first] = nxt;
                if last != 0 {
                    link[last] = split;
                }
                last = split;
            }
            remainder -= 1;
            if active == 0 && length > 0 {
                length -= 1;
                edge = pos + 1 - remainder;
            } else if active != 0 {
                active = link[active];
            }
        }
    }
    let m = start.len();
    let sep = a.len();
    let mut depth = vec![0usize; m];
    let mut order = Vec::with_capacity(m);
    let mut stack = vec![0usize];
    while let Some(v) = stack.pop() {
        order.push(v);
        for &u in kids[v].iter() {
            if u != NONE {
                depth[u] = depth[v] + end[u].min(n) - start[u];
                stack.push(u);
            }
        }
    }
    let mut side = vec![0u8; m];
    let mut best = 0;
    for &v in order.iter().rev() {
        let mut leaf = true;
        for &u in kids[v].iter() {
            if u != NONE {
                leaf = false;
                side[v] |= side[u];
            }
        }
        if leaf {
            side[v] = if n - depth[v] <= sep { 1 } else { 2 };
        } else if side[v] == 3 && depth[v] > best {
            best = depth[v];
        }
    }
    best
}
```

</details>

#### What it costs
`O(n · σ)` time with dictionaries or arrays of children for an alphabet of `σ` letters (`O(n)` for a fixed alphabet),
`O(n)` nodes. The naive suffix trie is `O(n²)` nodes; building the tree by inserting suffixes one by one is `O(n²)`
time. Memory per node is the practical cost: real tools prefer suffix arrays for large texts.

#### Pitfalls
- Inserting every suffix from the root separately: quadratic.
- Forgetting the unique end markers, so some suffixes end inside an edge and have no leaf.
- Taking the deepest node with leaves from either string rather than from both.
- Counting the separator into the depth: a node whose label contains `#` has only one leaf, so it never has both sides.
