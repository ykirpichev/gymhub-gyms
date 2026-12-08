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

<details><summary>The same in C++</summary>

```cpp
#include <array>
#include <string>
#include <vector>
using namespace std;

// A suffix automaton of doc (every substring of doc is a path from the start state), then walk
// `output` through it: on a missing transition follow suffix links, which keep the longest
// suffix of the current match that still occurs in doc.
string solve(string& doc, string& output) {
    vector<array<int, 26>> next(1);
    next[0].fill(-1);
    vector<int> link{-1}, length{0};
    int last = 0;
    for (char ch : doc) {
        int c = ch - 'a', cur = next.size();
        next.emplace_back();
        next.back().fill(-1);
        link.push_back(0);
        length.push_back(length[last] + 1);
        int p = last;
        while (p != -1 && next[p][c] == -1) next[p][c] = cur, p = link[p];
        if (p != -1) {
            int q = next[p][c];
            if (length[q] == length[p] + 1) {
                link[cur] = q;
            } else {
                int clone = next.size();
                next.push_back(next[q]);
                link.push_back(link[q]);
                length.push_back(length[p] + 1);
                while (p != -1 && next[p][c] == q) next[p][c] = clone, p = link[p];
                link[q] = link[cur] = clone;
            }
        }
        last = cur;
    }
    int v = 0, l = 0, best = 0, best_end = -1;
    for (int i = 0; i < (int)output.size(); ++i) {
        int c = output[i] - 'a';
        while (v && next[v][c] == -1) v = link[v], l = length[v];
        if (next[v][c] != -1) v = next[v][c], ++l;
        else l = 0;
        if (l > best) best = l, best_end = i;
    }
    return best ? output.substr(best_end - best + 1, best) : "";
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// A suffix automaton of doc (every substring of doc is a path from the start state), then walk
// `output` through it: on a missing transition follow suffix links, which keep the longest
// suffix of the current match that still occurs in doc.
pub fn solve(doc: String, output: String) -> String {
    const NONE: usize = usize::MAX;
    let mut next: Vec<[usize; 26]> = vec![[NONE; 26]];
    let mut link: Vec<usize> = vec![NONE];
    let mut length: Vec<usize> = vec![0];
    let mut last = 0;
    for b in doc.bytes() {
        let c = (b - b'a') as usize;
        let cur = next.len();
        next.push([NONE; 26]);
        link.push(0);
        length.push(length[last] + 1);
        let mut p = last;
        while p != NONE && next[p][c] == NONE {
            next[p][c] = cur;
            p = link[p];
        }
        if p != NONE {
            let q = next[p][c];
            if length[q] == length[p] + 1 {
                link[cur] = q;
            } else {
                let clone = next.len();
                next.push(next[q]);
                link.push(link[q]);
                length.push(length[p] + 1);
                while p != NONE && next[p][c] == q {
                    next[p][c] = clone;
                    p = link[p];
                }
                link[q] = clone;
                link[cur] = clone;
            }
        }
        last = cur;
    }
    let out = output.as_bytes();
    let (mut v, mut l, mut best, mut best_end) = (0usize, 0usize, 0usize, 0usize);
    for (i, &b) in out.iter().enumerate() {
        let c = (b - b'a') as usize;
        while v != 0 && next[v][c] == NONE {
            v = link[v];
            l = length[v];
        }
        if next[v][c] != NONE {
            v = next[v][c];
            l += 1;
        } else {
            l = 0;
        }
        if l > best {
            best = l;
            best_end = i;
        }
    }
    if best == 0 { String::new() } else { output[best_end + 1 - best..best_end + 1].to_string() }
}
```

</details>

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
