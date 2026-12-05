#### The idea
**Every substring is a prefix of some suffix.** A trie of all suffixes (the **suffix trie**) therefore contains every
substring of the text as a path from the root, and every distinct substring exactly once. Annotating each node with
the number of suffixes that pass through it turns "count occurrences of `q`" into "walk `q`, read the counter".

```mermaid
flowchart TB
  r((root)) -- b --> b1["b ·1"]
  b1 -- a --> b2["ba ·1"]
  b2 -- "n…" --> b3["ban… ·1"]
  r -- a --> a1["a ·3"]
  a1 -- n --> a2["an ·2"]
  a2 -- a --> a3["ana ·2"]
  a3 -- n --> a4["anan ·1"]
  r -- n --> n1["n ·2"]
  n1 -- a --> n2["na ·2"]
  n2 -- n --> n3["nan ·1"]
```

Part of the suffix trie of `banana` with counters: `ana` occurs twice, `nan` once, `a` three times.

The catch is size. A text of length `n` has up to `n(n+1)/2` distinct substrings, so the suffix trie has `Θ(n²)` nodes
in the worst case (any text with few repeats). That is why this exercise caps the text at 600 letters, and why the
next exercises build **compressed** versions: the suffix array (sorted suffixes, `O(n)` space) and the suffix
automaton (`≤ 2n` states). A suffix tree is the suffix trie with chains of single-child nodes collapsed into edges
labelled by text ranges: `O(n)` nodes, built in `O(n)` by Ukkonen's algorithm.

#### A solution
```python
def solve(text, queries):
    children = [{}]
    count = [0]
    n = len(text)
    for i in range(n):                          # insert every suffix
        node = 0
        for j in range(i, n):
            ch = text[j]
            nxt = children[node].get(ch)
            if nxt is None:
                nxt = len(children)
                children[node][ch] = nxt
                children.append({})
                count.append(0)
            node = nxt
            count[node] += 1                    # one more suffix starts with this node's string

    counts = []
    for q in queries:
        node = 0
        for ch in q:
            node = children[node].get(ch, -1)
            if node == -1:
                break
        counts.append(0 if node == -1 else count[node])
    return {"distinct": len(children) - 1, "counts": counts}
```

#### What it costs
`O(n²)` time and nodes to build, `O(|q|)` per query, independent of the text length. For a short text that is queried
millions of times (a system prompt, a dictionary of codes) that trade is fine. For anything long it is not: a
100,000-character text would need up to 5 billion nodes.

#### Pitfalls
- Counting only at the **end** of each suffix: that counts suffixes equal to `q`, not suffixes starting with `q`.
- Answering with a scan of the text per query: correct, but it ignores the index; for long texts and many queries
  it is the slow path the trie exists to avoid.
- Counting the root as a substring (the empty string).
- Assuming `str.count` counts overlapping occurrences: `"aaa".count("aa")` is 1, the answer here is 2.
