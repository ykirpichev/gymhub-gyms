#### The idea
Count, then select. A dictionary pass gives each query's count and latest time in the window, and a size-`k` heap picks the best `k` by one composite key. Negating the "larger is better" fields lets a single ascending order express all three rules.

#### A solution
```python
import heapq


def solve(log, now, window, k):
    count, last = {}, {}
    for t, query in log:
        if now - window < t <= now:
            count[query] = count.get(query, 0) + 1
            last[query] = max(last.get(query, t), t)
    return heapq.nsmallest(k, count, key=lambda q: (-count[q], -last[q], q))
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

// Count each query inside (now - window, now] and remember its latest time; rank by
// (count desc, latest desc, query asc) and keep the first k with a partial sort.
vector<string> solve(vector<pair<int, string>>& log, int now, int window, int k) {
    unordered_map<string, pair<int, int>> stats;  // query -> (count, latest)
    for (auto& [t, query] : log) {
        if (now - window < t && t <= now) {
            auto& s = stats[query];
            if (s.first++ == 0 || t > s.second) s.second = t;
        }
    }
    vector<tuple<int, int, string>> ranked;
    ranked.reserve(stats.size());
    for (auto& [query, s] : stats) ranked.emplace_back(-s.first, -s.second, query);
    size_t keep = min<size_t>(k, ranked.size());
    partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end());
    vector<string> out;
    for (size_t i = 0; i < keep; ++i) out.push_back(get<2>(ranked[i]));
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::HashMap;

// Count each query inside (now - window, now] and remember its latest time; rank by
// (count desc, latest desc, query asc) and keep the first k.
pub fn solve(log: Vec<(i64, String)>, now: i64, window: i64, k: usize) -> Vec<String> {
    let mut stats: HashMap<String, (i64, i64)> = HashMap::new(); // query -> (count, latest)
    for (t, query) in log {
        if now - window < t && t <= now {
            let s = stats.entry(query).or_insert((0, t));
            s.0 += 1;
            s.1 = s.1.max(t);
        }
    }
    let mut ranked: Vec<(i64, i64, String)> = stats.into_iter().map(|(q, (c, last))| (-c, -last, q)).collect();
    let keep = k.min(ranked.len());
    if keep > 0 && keep < ranked.len() {
        ranked.select_nth_unstable(keep - 1);
        ranked.truncate(keep);
    }
    ranked.sort_unstable();
    ranked.into_iter().take(keep).map(|(_, _, q)| q).collect()
}
```

</details>

#### What it costs
`O(n)` to count and `O(m log k)` to select, where `m` is the number of distinct queries in the window. Memory is `O(m)`. In a real service the log never fits in memory: a streaming system keeps per-minute buckets of counts, drops whole buckets as they leave the window, and approximates the counts of rare queries with a Count-Min sketch, but the ranking step is the same heap.

#### Pitfalls
- An off-by-one at the window edges: `now - window` is excluded, `now` is included.
- Using the latest time over the whole log instead of within the window.
- Breaking ties by first appearance: the spec asks for recency first, then string order.
