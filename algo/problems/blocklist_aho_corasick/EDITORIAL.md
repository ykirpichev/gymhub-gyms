#### The idea
**Aho–Corasick** is KMP for many patterns at once. Build a trie of the patterns; each node is a string (the path from
the root). The **failure link** of node `v` points to the node of the longest proper suffix of `v`'s string that is
also a trie node. While scanning, the current node is always the longest suffix of the text so far that is a prefix of
some pattern; on a mismatch, the failure link is the next-longest candidate.

```mermaid
flowchart TB
  root((ε)) -- a --> a((a))
  a -- b --> ab(("ab ✓"))
  ab -- c --> abc(("abc ✓"))
  root -- b --> b((b))
  b -- a --> ba((ba))
  ba -- b --> bab(("bab ✓"))
  root -- c --> c(("c ✓"))
  bab -. fail .-> ab
  ba -. fail .-> a
  abc -. fail .-> c
  ab -. fail .-> b
```

The example's trie (✓ marks pattern ends). After reading `…bab`, the scan sits at `bab`; its failure link `ab` is
also a pattern, so that position ends **two** patterns. Walking failure chains at every position can be slow (a text
of `aaaa…` with patterns `a, aa, aaa, …`). Instead count how often each node is visited, then add each node's count
to its failure parent in reverse BFS order: deeper nodes first, so counts accumulate up the **failure tree**.

#### A solution
```python
from collections import deque


def solve(text, patterns):
    goto = [{}]
    end = []
    for p in patterns:                              # 1. trie
        node = 0
        for ch in p:
            nxt = goto[node].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[node][ch] = nxt
                goto.append({})
            node = nxt
        end.append(node)

    fail = [0] * len(goto)                          # 2. failure links, BFS order
    order = []
    queue = deque(goto[0].values())
    while queue:
        u = queue.popleft()
        order.append(u)
        for ch, v in goto[u].items():
            f = fail[u]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[v] = goto[f].get(ch, 0) if goto[f].get(ch, 0) != v else 0
            queue.append(v)

    hits = [0] * len(goto)                          # 3. one scan of the text
    node = 0
    for ch in text:
        while node and ch not in goto[node]:
            node = fail[node]
        node = goto[node].get(ch, 0)
        hits[node] += 1

    for v in reversed(order):                       # 4. push counts up the failure tree
        hits[fail[v]] += hits[v]
    return [hits[e] for e in end]
```

<details><summary>The same in C++</summary>

```cpp
#include <array>
#include <string>
#include <vector>
using namespace std;

// Aho-Corasick with a full goto table over 'a'..'z': missing transitions point where the failure
// link would lead, so the scan is one table lookup per character. Each node counts its visits;
// adding counts up the failure links (deepest first) gives every pattern's occurrences.
vector<long long> solve(string& text, vector<string>& patterns) {
    vector<array<int, 26>> go(1);
    go[0].fill(-1);
    vector<int> end;
    for (auto& p : patterns) {
        int node = 0;
        for (char ch : p) {
            int c = ch - 'a';
            if (go[node][c] == -1) {
                go[node][c] = go.size();
                go.emplace_back();
                go.back().fill(-1);
            }
            node = go[node][c];
        }
        end.push_back(node);
    }
    vector<int> fail(go.size(), 0), order;
    for (int c = 0; c < 26; ++c) {
        if (go[0][c] == -1) go[0][c] = 0;
        else order.push_back(go[0][c]);
    }
    for (size_t h = 0; h < order.size(); ++h) {
        int u = order[h];
        for (int c = 0; c < 26; ++c) {
            int v = go[u][c];
            if (v == -1) {
                go[u][c] = go[fail[u]][c];
            } else {
                fail[v] = go[fail[u]][c];
                order.push_back(v);
            }
        }
    }
    vector<long long> hits(go.size(), 0);
    int node = 0;
    for (char ch : text) ++hits[node = go[node][ch - 'a']];
    for (int i = order.size() - 1; i >= 0; --i) hits[fail[order[i]]] += hits[order[i]];
    vector<long long> out;
    for (int e : end) out.push_back(hits[e]);
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Aho-Corasick with a full goto table over 'a'..'z': missing transitions point where the failure
// link would lead, so the scan is one table lookup per character. Each node counts its visits;
// adding counts up the failure links (deepest first) gives every pattern's occurrences.
pub fn solve(text: String, patterns: Vec<String>) -> Vec<i64> {
    const NONE: usize = usize::MAX;
    let mut go: Vec<[usize; 26]> = vec![[NONE; 26]];
    let mut end = Vec::with_capacity(patterns.len());
    for p in &patterns {
        let mut node = 0;
        for b in p.bytes() {
            let c = (b - b'a') as usize;
            if go[node][c] == NONE {
                go[node][c] = go.len();
                go.push([NONE; 26]);
            }
            node = go[node][c];
        }
        end.push(node);
    }
    let mut fail = vec![0usize; go.len()];
    let mut order = Vec::new();
    for c in 0..26 {
        if go[0][c] == NONE {
            go[0][c] = 0;
        } else {
            order.push(go[0][c]);
        }
    }
    let mut h = 0;
    while h < order.len() {
        let u = order[h];
        h += 1;
        for c in 0..26 {
            let v = go[u][c];
            if v == NONE {
                go[u][c] = go[fail[u]][c];
            } else {
                fail[v] = go[fail[u]][c];
                order.push(v);
            }
        }
    }
    let mut hits = vec![0i64; go.len()];
    let mut node = 0;
    for b in text.bytes() {
        node = go[node][(b - b'a') as usize];
        hits[node] += 1;
    }
    for &u in order.iter().rev() {
        hits[fail[u]] += hits[u];
    }
    end.iter().map(|&e| hits[e]).collect()
}
```

</details>

The `!= v` check handles depth-1 nodes: their failure link must be the root, not themselves.

#### What it costs
`O(P·σ)` to build with dict children (`P` = total pattern length), `O(|text|)` amortized to scan (each fallback
shortens the current match, which grew by at most one per character), and `O(P)` to aggregate. Reporting every
**position** of every match instead of counts adds `O(number of matches)`, using "dictionary suffix links" that skip
non-pattern nodes.

Real uses: virus and intrusion signatures (Snort, ClamAV), `grep -F` with many strings, blocklists for generated
text, and tokenizers that match a vocabulary of byte strings. Turning the failure links into a full transition table
gives a DFA, the basis of regex engines.

#### Pitfalls
- Counting only `hits[end[i]]` without the failure-tree pass: a match of `bab` also contains `ab`.
- Walking the failure chain at every text position to collect matches: correct, but quadratic on `aaaa…`.
- Setting the failure link of a depth-1 node to itself.
- Giving duplicate patterns separate trie nodes, or deduplicating them and losing an answer slot.
