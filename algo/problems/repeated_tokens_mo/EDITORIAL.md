#### The idea
**Mo's algorithm** works whenever a window answer can be updated in `O(1)` (or `O(log n)`) per added or removed
element, and all queries are known in advance. The block sort bounds the pointer movement: `r` sweeps `n` per block
(`n / B` blocks), `l` moves at most `B` per query, so `O(n²/B + q·B)`, minimised at `B = n/√q`. Variants handle updates
(a third time dimension) and trees (on an Euler tour).

```mermaid
flowchart LR
    A["sort queries by (block of l, r)"] --> B["move window edges one step at a time"]
    B --> C["update counts and the answer in O(1)"]
    C --> D["store answer by original index"]
```

#### A solution
```python
def solve(tokens, queries):
    n, q = len(tokens), len(queries)
    block = max(1, int(n / max(1, q) ** 0.5))
    order = sorted(range(q), key=lambda i: (queries[i][0] // block,
                                            queries[i][1] if (queries[i][0] // block) % 2 == 0 else -queries[i][1]))
    count = [0] * (max(tokens) + 1 if tokens else 1)
    repeated = 0
    lo, hi = 0, -1                         # current window tokens[lo..hi]
    out = [0] * q
    for i in order:
        l, r = queries[i]
        while hi < r:
            hi += 1
            t = tokens[hi]
            count[t] += 1
            if count[t] == 2:
                repeated += 1
        while lo > l:
            lo -= 1
            t = tokens[lo]
            count[t] += 1
            if count[t] == 2:
                repeated += 1
        while hi > r:
            t = tokens[hi]
            if count[t] == 2:
                repeated -= 1
            count[t] -= 1
            hi -= 1
        while lo < l:
            t = tokens[lo]
            if count[t] == 2:
                repeated -= 1
            count[t] -= 1
            lo += 1
        out[i] = repeated
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

// Mo's algorithm: sort queries by (block of l, r alternating), slide the window, O(1) per step.
vector<int> solve(vector<int>& tokens, vector<vector<int>>& queries) {
    int n = tokens.size(), q = queries.size();
    int block = max(1, (int)(n / sqrt((double)max(1, q))));
    vector<int> order(q);
    for (int i = 0; i < q; ++i) order[i] = i;
    sort(order.begin(), order.end(), [&](int a, int b) {
        int ba = queries[a][0] / block, bb = queries[b][0] / block;
        if (ba != bb) return ba < bb;
        return ba % 2 == 0 ? queries[a][1] < queries[b][1] : queries[a][1] > queries[b][1];
    });
    vector<int> count(*max_element(tokens.begin(), tokens.end()) + 1, 0), out(q);
    int lo = 0, hi = -1, repeated = 0;
    auto add = [&](int t) { if (++count[t] == 2) ++repeated; };
    auto remove = [&](int t) { if (count[t]-- == 2) --repeated; };
    for (int i : order) {
        int l = queries[i][0], r = queries[i][1];
        while (hi < r) add(tokens[++hi]);
        while (lo > l) add(tokens[--lo]);
        while (hi > r) remove(tokens[hi--]);
        while (lo < l) remove(tokens[lo++]);
        out[i] = repeated;
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Mo's algorithm: sort queries by (block of l, r alternating), slide the window, O(1) per step.
pub fn solve(tokens: Vec<usize>, queries: Vec<(usize, usize)>) -> Vec<usize> {
    let n = tokens.len();
    let q = queries.len();
    let block = ((n as f64 / (q.max(1) as f64).sqrt()) as usize).max(1);
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| {
        let (ba, bb) = (queries[a].0 / block, queries[b].0 / block);
        if ba != bb {
            ba.cmp(&bb)
        } else if ba % 2 == 0 {
            queries[a].1.cmp(&queries[b].1)
        } else {
            queries[b].1.cmp(&queries[a].1)
        }
    });
    let mut count = vec![0usize; tokens.iter().cloned().max().unwrap_or(0) + 1];
    let mut out = vec![0usize; q];
    let (mut lo, mut hi) = (0usize, 0usize); // window tokens[lo..hi), half-open
    let mut repeated = 0usize;
    for &i in &order {
        let (l, r) = (queries[i].0, queries[i].1 + 1);
        while hi < r {
            count[tokens[hi]] += 1;
            if count[tokens[hi]] == 2 {
                repeated += 1;
            }
            hi += 1;
        }
        while lo > l {
            lo -= 1;
            count[tokens[lo]] += 1;
            if count[tokens[lo]] == 2 {
                repeated += 1;
            }
        }
        while hi > r {
            hi -= 1;
            if count[tokens[hi]] == 2 {
                repeated -= 1;
            }
            count[tokens[hi]] -= 1;
        }
        while lo < l {
            if count[tokens[lo]] == 2 {
                repeated -= 1;
            }
            count[tokens[lo]] -= 1;
            lo += 1;
        }
        out[i] = repeated;
    }
    out
}
```

</details>

#### What it costs
`O((n + q)·√n)` time and `O(n + V)` memory for a vocabulary of `V` ids. This particular query also has an
`O((n + q) log n)` offline solution with a Fenwick tree (sweep `r`, track each token's second-to-last occurrence), but
Mo's works unchanged for counts like "exactly twice" or "sum of count²", where that trick does not.

#### Pitfalls
- Recomputing each window from scratch: `O(n · q)`.
- Sorting queries by `l` only: `r` jumps back and forth across the whole list.
- Shrinking before growing with `lo > hi` in between, which makes counts negative; grow first, then shrink.
- Returning answers in the sorted order instead of the original one.
