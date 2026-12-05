#### The idea
Think of the sorted suffixes as the leaves of a suffix trie read left to right. Each suffix `sa[i]` is a path of
`n − sa[i]` nodes; the first `lcp[i]` of them are shared with the previous suffix's path (and, by sortedness, with all
earlier paths that share them). So suffix `sa[i]` adds exactly `n − sa[i] − lcp[i]` new nodes, that is, new distinct
substrings:

`distinct = Σ (n − sa[i] − lcp[i]) = n(n+1)/2 − Σ lcp[i]`.

```mermaid
flowchart LR
  s0["a  · lcp 0 · +1"] --> s1["aa · lcp 1 · +1"] --> s2["aaa · lcp 2 · +1"] --> s3["aaaa · lcp 3 · +1"]
```

For `aaaa`: sorted suffixes `a, aa, aaa, aaaa`, each adds one new substring, `distinct = 10 − (0 + 1 + 2 + 3) = 4`,
and `max lcp = 3` gives the repeat `aaa`.

A substring that occurs twice is a common prefix of two different suffixes. The longest common prefix of two suffixes
is the **minimum** of the `lcp` values between them in `sa`, so the best pair is always adjacent, and the answer's
length is `max(lcp)`. Because `sa` is sorted, the first adjacent pair that reaches the maximum gives the
lexicographically smallest repeat.

#### A solution
```python
def suffix_array(text):
    n = len(text)
    rank = [ord(c) for c in text]
    sa = list(range(n))
    M = max(n, 256) + 2
    k = 1
    while True:
        keys = [rank[i] * M + (rank[i + k] + 1 if i + k < n else 0) for i in range(n)]
        sa.sort(key=keys.__getitem__)
        new_rank = [0] * n
        r = 0
        for idx in range(1, n):
            if keys[sa[idx]] != keys[sa[idx - 1]]:
                r += 1
            new_rank[sa[idx]] = r
        rank = new_rank
        if r == n - 1 or k >= n:
            break
        k *= 2
    lcp = [0] * n
    h = 0
    for i in range(n):
        p = rank[i]
        if p == 0:
            h = 0
            continue
        j = sa[p - 1]
        while i + h < n and j + h < n and text[i + h] == text[j + h]:
            h += 1
        lcp[p] = h
        if h:
            h -= 1
    return sa, lcp


def solve(text):
    n = len(text)
    sa, lcp = suffix_array(text)
    distinct = n * (n + 1) // 2 - sum(lcp)
    best = max(lcp)
    repeat = ""
    if best:
        i = lcp.index(best)                        # first in sorted order: smallest
        repeat = text[sa[i]:sa[i] + best]
    return {"distinct": distinct, "longest_repeat": repeat}
```

#### What it costs
The suffix array dominates: `O(n log² n)` here. The two answers are `O(n)` on top.

These statistics are cheap proxies in data work: `distinct / (n(n+1)/2)` measures how repetitive a document is, and a
long `longest_repeat` flags copy-pasted boilerplate. Deduplication pipelines for language-model training data use
suffix arrays over the whole corpus to find and drop repeated spans above a length threshold, which is this
exercise's `max lcp` generalized to "every adjacent pair with `lcp ≥ L`".

The **longest substring occurring at least `k` times** is the maximum, over windows of `k − 1` consecutive `lcp`
values, of the window minimum: a sliding-window minimum (a monotonic deque) over the LCP array.

#### Pitfalls
- Building the set of all substrings: `Θ(n²)` strings, `Θ(n³)` characters.
- Taking the longest repeat from the first maximum of `lcp` in **text** order instead of suffix-array order: not the
  lexicographically smallest.
- Forgetting overlap: in `aaaa`, `aaa` occurs at 0 and 1, which counts as twice.
- Returning `None` or `" "` instead of `""` when nothing repeats.
