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

// Every suffix contributes its length minus the prefix it shares with the previous suffix in
// sorted order; the largest LCP is the longest substring that occurs twice.
pair<long long, string> solve(string& text) {
    long long n = text.size();
    auto [sa, lcp] = suffix_array(text);
    long long distinct = n * (n + 1) / 2;
    int best = 0, at = 0;
    for (int i = 0; i < (int)n; ++i) {
        distinct -= lcp[i];
        if (lcp[i] > best) best = lcp[i], at = i;
    }
    return {distinct, best ? text.substr(sa[at], best) : ""};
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

// Every suffix contributes its length minus the prefix it shares with the previous suffix in
// sorted order; the largest LCP is the longest substring that occurs twice.
pub fn solve(text: String) -> (i64, String) {
    let n = text.len() as i64;
    let (sa, lcp) = suffix_array(text.as_bytes());
    let distinct = n * (n + 1) / 2 - lcp.iter().sum::<usize>() as i64;
    let (mut best, mut at) = (0, 0);
    for (i, &h) in lcp.iter().enumerate() {
        if h > best {
            best = h;
            at = i;
        }
    }
    (distinct, text[sa[at]..sa[at] + best].to_string())
}
```

</details>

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
