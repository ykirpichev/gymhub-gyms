#### The idea
A **sparse table** stores the answer for every window whose length is a power of two: level `k` has
`n − 2^k + 1` entries, so `O(n log n)` values in total. Each level is built from the previous one by **doubling**:
a window of `2^k` is two adjacent windows of `2^(k−1)`.

A query `[l, r]` of length `L` takes `k = ⌊log₂ L⌋` and the two windows `[l, l + 2^k)` and `(r − 2^k, r]`. Together they
cover `[l, r]`, overlapping in the middle. For an **idempotent** operation (`max`, `min`, `gcd`, bitwise `and`/`or`)
counting an element twice changes nothing, so the answer is `O(1)`.

<figure class="diagram">
<svg viewBox="0 0 560 120" width="560" role="img" aria-label="Two overlapping power-of-two windows cover a query range">
<g class="d-box">
<rect x="20" y="70" width="60" height="26"/><rect x="80" y="70" width="60" height="26"/><rect x="140" y="70" width="60" height="26"/><rect x="200" y="70" width="60" height="26"/>
<rect x="260" y="70" width="60" height="26"/><rect x="320" y="70" width="60" height="26"/><rect x="380" y="70" width="60" height="26"/><rect x="440" y="70" width="60" height="26"/>
</g>
<g class="d-text" text-anchor="middle">
<text x="50" y="88">3</text><text x="110" y="88">9</text><text x="170" y="88">4</text><text x="230" y="88">4</text>
<text x="290" y="88">7</text><text x="350" y="88">1</text><text x="410" y="88">8</text><text x="470" y="88">2</text>
</g>
<rect x="200" y="38" width="240" height="20" rx="4" class="d-a"/><text x="320" y="53" class="d-text" text-anchor="middle">table[2][3] = 8</text>
<rect x="140" y="12" width="240" height="20" rx="4" class="d-b"/><text x="260" y="27" class="d-text" text-anchor="middle">table[2][2] = 7</text>
<text x="20" y="114" class="d-muted">query [2, 6]: length 5, k = 2, answer max(table[2][2], table[2][3]) = 8</text>
</svg>
<figcaption>Steps 2..5 and 3..6 overlap on 3..5; for max that is harmless.</figcaption>
</figure>

#### A solution
```python
def solve(mem, queries):
    table = [mem]
    half = 1
    while 2 * half <= len(mem):
        prev = table[-1]
        table.append(list(map(max, prev[:-half], prev[half:])))   # windows of length 2 * half
        half *= 2
    out = []
    for l, r in queries:
        k = (r - l + 1).bit_length() - 1
        row = table[k]
        a, b = row[l], row[r - (1 << k) + 1]
        out.append(a if a > b else b)
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// table[k][i] = max of mem[i .. i + 2^k - 1]. A query [l, r] is covered by two overlapping blocks
// of length 2^k with 2^k <= r - l + 1 < 2^(k+1): O(1) per query after O(n log n) building.
vector<long long> solve(vector<long long>& mem, vector<vector<int>>& queries) {
    int n = mem.size();
    vector<vector<long long>> table{mem};
    for (int half = 1; 2 * half <= n; half *= 2) {
        const vector<long long>& prev = table.back();
        vector<long long> row(n - 2 * half + 1);
        for (size_t i = 0; i < row.size(); ++i) row[i] = max(prev[i], prev[i + half]);
        table.push_back(move(row));
    }
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        int l = q[0], r = q[1], k = 31 - __builtin_clz(r - l + 1);
        out.push_back(max(table[k][l], table[k][r - (1 << k) + 1]));
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// table[k][i] = max of mem[i .. i + 2^k - 1]. A query [l, r] is covered by two overlapping blocks
// of length 2^k with 2^k <= r - l + 1 < 2^(k+1): O(1) per query after O(n log n) building.
pub fn solve(mem: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<i64> {
    let n = mem.len();
    let mut table = vec![mem];
    let mut half = 1;
    while 2 * half <= n {
        let prev = table.last().unwrap();
        let row: Vec<i64> = (0..=n - 2 * half).map(|i| prev[i].max(prev[i + half])).collect();
        table.push(row);
        half *= 2;
    }
    queries
        .iter()
        .map(|&(l, r)| {
            let k = (usize::BITS - 1 - (r - l + 1).leading_zeros()) as usize;
            table[k][l].max(table[k][r + 1 - (1 << k)])
        })
        .collect()
}
```

</details>

#### What it costs
`O(n log n)` time and memory to build, `O(1)` per query. A segment tree builds in `O(n)` and answers in `O(log n)`,
but also supports updates; a sparse table is for data that never changes.

Uses: range-minimum queries over an Euler tour give `O(1)` LCA; the LCP array of a suffix array plus a sparse table
gives the longest common prefix of **any** two suffixes in `O(1)` (the string track uses this); and "max over the last
`k` steps" dashboards over recorded traces.

For a **non-idempotent** operation such as `sum`, the overlap double-counts. Use prefix sums instead, or the
**disjoint** sparse table variant, which splits each query at one level's midpoint.

#### Pitfalls
- `math.log2` on lengths: floating-point rounding can be off by one near powers of two; `bit_length()` is exact.
- Building each level with a Python loop over indices: correct, but several times slower than the `map(max, …)` slices.
- Using the overlap trick for sums.
- Off-by-one in the second window: it starts at `r − 2^k + 1`, not `r − 2^k`.
