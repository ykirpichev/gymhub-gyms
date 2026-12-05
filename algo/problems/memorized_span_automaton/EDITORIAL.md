#### The idea
Group the substrings of `doc` by their **end positions** (the set of places in `doc` where they end). Substrings with
the same end-position set behave identically for "what can follow", and they form one **state** of the suffix
automaton: a contiguous range of lengths, all suffixes of the longest one. The **suffix link** of a state points to the
state of its next-shorter suffix that has a larger end-position set. That yields at most `2n − 1` states, and the
automaton can be built online.

```mermaid
flowchart LR
  s0((0)) -- a --> s1(("1: a"))
  s1 -- b --> s2(("2: ab"))
  s2 -- b --> s3(("3: abb"))
  s0 -- b --> s4(("4: b"))
  s4 -- b --> s3
  s3 -. link .-> s4
  s2 -. link .-> s4
  s4 -. link .-> s0
  s1 -. link .-> s0
```

The suffix automaton of `abb`. State 4 was **cloned** from state 2 when the second `b` arrived: before that, `b` and
`ab` ended at the same place, after it `b` also ends at position 2 while `ab` does not.

**Streaming a second string** is the matching half. Keep a state `v` and a length `l` such that the last `l` letters
read form a substring of `doc` that lives in `v`. On letter `c`: if `v` has a `c`-transition, take it and add one.
Otherwise drop letters from the front by following suffix links (each link shortens the match to `length[link]`) until
a `c`-transition exists or you are back at the start. This is exactly how KMP falls back, generalized to all
substrings.

#### A solution
```python
def solve(doc, output):
    nxt = [{}]
    link = [-1]
    length = [0]
    last = 0
    for c in doc:                                   # build the automaton of doc, one letter at a time
        cur = len(nxt)
        nxt.append({}); link.append(0); length.append(length[last] + 1)
        p = last
        while p != -1 and c not in nxt[p]:
            nxt[p][c] = cur
            p = link[p]
        if p != -1:
            q = nxt[p][c]
            if length[q] == length[p] + 1:
                link[cur] = q
            else:                                   # split q: clone the shorter part
                clone = len(nxt)
                nxt.append(dict(nxt[q])); link.append(link[q]); length.append(length[p] + 1)
                while p != -1 and nxt[p].get(c) == q:
                    nxt[p][c] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur

    v = l = 0
    best, best_end = 0, -1
    for i, c in enumerate(output):                  # stream output through it
        while v and c not in nxt[v]:
            v = link[v]
            l = length[v]
        if c in nxt[v]:
            v = nxt[v][c]
            l += 1
        else:
            l = 0
        if l > best:                                # strict: the earliest end wins ties
            best, best_end = l, i
    return output[best_end - best + 1:best_end + 1] if best else ""
```

#### What it costs
Building is `O(n)` amortized states and transitions (with dict children, `O(n log σ)` or `O(n)` expected), and
streaming the second string is `O(m)` amortized: each letter raises `l` by at most one, and each suffix link lowers it.
Compare the alternatives: dynamic programming over both strings is `O(n·m)` (10 billion cells here); a generalized
suffix array of `doc#output` is `O((n + m) log² (n + m))`; binary search on the length with rolling hashes is
`O((n + m) log n)` with a small chance of collisions.

A suffix automaton also counts distinct substrings (`Σ length[v] − length[link[v]]`), counts occurrences of each
state (propagate end counts along suffix links, like the Aho–Corasick exercise), and finds the `k`-th substring in
lexicographic order. Its suffix-link tree is the suffix tree of the **reversed** string.

#### Pitfalls
- Forgetting to clone: linking `cur` to a `q` whose longest string is too long breaks the automaton silently.
- Cloning without copying `q`'s transitions (sharing the same dict object): later edits to one change both.
- After following a suffix link while streaming, keeping the old `l` instead of resetting it to `length[v]`.
- Updating the best on `>=` instead of `>`: that picks the **latest** end among ties.
