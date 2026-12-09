#### The idea
Misra–Gries (1982) is the deterministic answer to "which items are frequent?": `k` counters, an underestimate of at
most `n/(k+1)` for every item, and mergeable summaries (add two summaries' counters, then subtract the `(k+1)`-th
largest count from all and drop non-positive ones). **SpaceSaving** is a close cousin that overestimates instead.

| sketch        | answers                 | error                          |
| ------------- | ----------------------- | ------------------------------ |
| Misra–Gries   | heavy hitters, counts   | under by ≤ `n/(k+1)`, exact otherwise |
| count-min     | count of any item       | over by ≤ `εn` with prob. `1−δ` |
| HyperLogLog   | number of distinct items | ≈ `1.04/√m` relative           |

#### A solution
```python
def solve(tokens, k):
    counters = {}
    for t in tokens:
        if t in counters:
            counters[t] += 1
        elif len(counters) < k:
            counters[t] = 1
        else:
            # no free counter: this token and one occurrence of each tracked token cancel out
            for key in list(counters):
                counters[key] -= 1
                if counters[key] == 0:
                    del counters[key]
    return [[t, c] for t, c in sorted(counters.items())]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <unordered_map>
#include <vector>
using namespace std;

vector<vector<int>> solve(vector<int>& tokens, int k) {
    unordered_map<int, int> counters;
    for (int t : tokens) {
        auto it = counters.find(t);
        if (it != counters.end()) {
            ++it->second;
        } else if ((int)counters.size() < k) {
            counters[t] = 1;
        } else {
            for (auto c = counters.begin(); c != counters.end();) {
                if (--c->second == 0) c = counters.erase(c);
                else ++c;
            }
        }
    }
    vector<vector<int>> out;
    for (auto& [t, c] : counters) out.push_back({t, c});
    sort(out.begin(), out.end());
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::HashMap;

pub fn solve(tokens: Vec<i64>, k: usize) -> Vec<Vec<i64>> {
    let mut counters: HashMap<i64, i64> = HashMap::new();
    for t in tokens {
        if let Some(c) = counters.get_mut(&t) {
            *c += 1;
        } else if counters.len() < k {
            counters.insert(t, 1);
        } else {
            counters.retain(|_, c| {
                *c -= 1;
                *c > 0
            });
        }
    }
    let mut out: Vec<Vec<i64>> = counters.into_iter().map(|(t, c)| vec![t, c]).collect();
    out.sort();
    out
}
```

</details>

#### What it costs
`O(n)` amortised time (each decrement step costs `O(k)` and happens at most `n/(k+1)` times) and `O(k)` memory.

#### Pitfalls
- Storing the incoming token after a decrement step: it is cancelled along with the others.
- Removing counters while iterating over the same dictionary (Python) or map (C++ iterators, Rust borrow rules): collect or use `retain`.
- Reading the counters as exact counts: they are lower bounds.
