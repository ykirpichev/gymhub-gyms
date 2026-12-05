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
