#### The idea
A **suffix array** is the suffix tree's leaves in order, without the tree: `n` integers. All occurrences of a pattern
are the suffixes that start with it, and those sit in one contiguous block of `sa` (binary search finds it). The
**LCP array** adds the shared-prefix length of neighbours, and with it most suffix-tree algorithms work on the array.

**Prefix doubling**: after round `t`, `rank[i]` orders suffixes by their first `2^t` characters. Two suffixes compare by
their first `2k` characters exactly as the pairs `(rank_k[i], rank_k[i + k])` compare, so each round is one sort.

<figure class="diagram">
<svg viewBox="0 0 560 120" width="560" role="img" aria-label="The rank of a 2k-prefix is the pair of two k-prefix ranks">
<g class="d-box">
<rect x="20" y="40" width="40" height="28"/><rect x="60" y="40" width="40" height="28"/><rect x="100" y="40" width="40" height="28"/><rect x="140" y="40" width="40" height="28"/>
<rect x="180" y="40" width="40" height="28"/><rect x="220" y="40" width="40" height="28"/><rect x="260" y="40" width="40" height="28"/><rect x="300" y="40" width="40" height="28"/>
</g>
<rect x="100" y="76" width="80" height="18" rx="3" class="d-a"/><rect x="180" y="76" width="80" height="18" rx="3" class="d-b"/>
<text x="140" y="89" class="d-text" text-anchor="middle">rank_k[i]</text><text x="220" y="89" class="d-text" text-anchor="middle">rank_k[i+k]</text>
<text x="180" y="112" class="d-muted" text-anchor="middle">→ rank_2k[i]: the order of the first 2k characters of suffix i</text>
<text x="120" y="30" class="d-muted" text-anchor="middle">i</text><text x="200" y="30" class="d-muted" text-anchor="middle">i + k</text>
</svg>
<figcaption>Doubling: two known ranks of length k make the rank of length 2k.</figcaption>
</figure>

**Kasai's algorithm** computes all LCPs in `O(n)`. Process suffixes in text order `i = 0, 1, …`. If suffix `i` shares
`h > 0` characters with the suffix just before it in `sa`, then suffix `i + 1` shares at least `h − 1` with **its**
predecessor (drop the first character of both). So `h` never restarts from zero; it falls by at most one per step and
rises at most `n` times in total.

#### A solution
```python
def solve(text):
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
        if r == n - 1 or k >= n:                  # all distinct: sorted
            break
        k *= 2

    lcp = [0] * n                                 # Kasai
    h = 0
    for i in range(n):
        p = rank[i]                               # rank is now the inverse of sa
        if p == 0:
            h = 0
            continue
        j = sa[p - 1]
        while i + h < n and j + h < n and text[i + h] == text[j + h]:
            h += 1
        lcp[p] = h
        if h:
            h -= 1
    return {"sa": sa, "lcp": lcp}
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <string>
#include <utility>
#include <vector>
using namespace std;

// Prefix doubling: sort suffixes by (rank of the first k chars, rank of the next k chars), double k
// until every rank is distinct. Then Kasai's algorithm: the LCP with the previous suffix in sorted
// order drops by at most one from one text position to the next.
static pair<vector<int>, vector<int>> suffix_array(const string& text) {
    int n = text.size();
    vector<int> sa(n), rank(n), tmp(n);
    for (int i = 0; i < n; ++i) sa[i] = i, rank[i] = (unsigned char)text[i];
    for (int k = 1;; k *= 2) {
        auto key = [&](int i) { return make_pair(rank[i], i + k < n ? rank[i + k] : -1); };
        sort(sa.begin(), sa.end(), [&](int a, int b) { return key(a) < key(b); });
        tmp[sa[0]] = 0;
        for (int i = 1; i < n; ++i) tmp[sa[i]] = tmp[sa[i - 1]] + (key(sa[i - 1]) < key(sa[i]));
        rank = tmp;
        if (rank[sa[n - 1]] == n - 1 || k >= n) break;
    }
    vector<int> lcp(n, 0);
    for (int i = 0, h = 0; i < n; ++i) {
        if (rank[i] == 0) {
            h = 0;
            continue;
        }
        int j = sa[rank[i] - 1];
        while (i + h < n && j + h < n && text[i + h] == text[j + h]) ++h;
        lcp[rank[i]] = h;
        if (h) --h;
    }
    return {sa, lcp};
}

pair<vector<int>, vector<int>> solve(string& text) {
    return suffix_array(text);
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Prefix doubling: sort suffixes by (rank of the first k chars, rank of the next k chars), double k
// until every rank is distinct. Then Kasai's algorithm: the LCP with the previous suffix in sorted
// order drops by at most one from one text position to the next.
fn suffix_array(text: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let n = text.len();
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<i64> = text.iter().map(|&b| b as i64).collect();
    let mut k = 1;
    loop {
        let key = |i: usize| (rank[i], if i + k < n { rank[i + k] } else { -1 });
        sa.sort_unstable_by_key(|&i| key(i));
        let mut next = vec![0i64; n];
        for i in 1..n {
            next[sa[i]] = next[sa[i - 1]] + if key(sa[i - 1]) < key(sa[i]) { 1 } else { 0 };
        }
        rank = next;
        if rank[sa[n - 1]] == n as i64 - 1 || k >= n {
            break;
        }
        k *= 2;
    }
    let mut lcp = vec![0usize; n];
    let mut h = 0;
    for i in 0..n {
        let p = rank[i] as usize;
        if p == 0 {
            h = 0;
            continue;
        }
        let j = sa[p - 1];
        while i + h < n && j + h < n && text[i + h] == text[j + h] {
            h += 1;
        }
        lcp[p] = h;
        h = h.saturating_sub(1);
    }
    (sa, lcp)
}

pub fn solve(text: String) -> (Vec<usize>, Vec<usize>) {
    suffix_array(text.as_bytes())
}
```

</details>

#### What it costs
Prefix doubling with comparison sorts is `O(n log² n)`; with radix sort per round it is `O(n log n)`. Linear-time
constructions exist (SA-IS, DC3) and are what libraries use (`libdivsufsort`, the FM-index in bioinformatics aligners
such as BWA and Bowtie). Kasai is `O(n)`. Memory is a few integer arrays, versus the `Θ(n²)` suffix trie.

What the pair unlocks: pattern search in `O(|q| log n)`; the number of distinct substrings
(`n(n+1)/2 − Σ lcp`) and the longest repeated substring (`max lcp`), both in the next exercise; the longest common
substring of two strings (concatenate with a separator); and, with a sparse table over `lcp`, the LCP of any two
suffixes in `O(1)`.

#### Pitfalls
- Sorting `text[i:]` slices: correct, but `O(n²)` memory (50,000 letters is over a gigabyte of suffix copies).
- Comparing tuples instead of packed integers: correct, several times slower in Python.
- An "off the end" key that collides with a real rank: shift real ranks by +1 so that "nothing" sorts first.
- Resetting `h` to 0 at every step of Kasai: correct but `O(n²)` on repetitive texts.
