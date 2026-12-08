#### The idea
Count with a hash map, then rank the distinct words by the key `(-count, word)`: higher count first, and on equal
counts the smaller string first. `heapq.nsmallest(k, ...)` with that key keeps only `k` candidates at a time.

#### A solution
```python
import heapq
from collections import Counter


def solve(words, k):
    counts = Counter(words)
    return heapq.nsmallest(k, counts, key=lambda w: (-counts[w], w))
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

vector<string> solve(vector<string>& words, int k) {
    unordered_map<string, int> counts;
    counts.reserve(words.size());
    for (const string& word : words) counts[word]++;
    vector<pair<int, const string*>> ranked;
    ranked.reserve(counts.size());
    for (const auto& [word, count] : counts) ranked.push_back({count, &word});
    auto better = [](const auto& x, const auto& y) {
        return x.first != y.first ? x.first > y.first : *x.second < *y.second;
    };
    partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(), better);
    vector<string> out;
    out.reserve(k);
    for (int i = 0; i < k; ++i) out.push_back(*ranked[i].second);
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::HashMap;

// Count with a hash map, then sort by (count descending, word ascending) and keep k.
pub fn solve(words: Vec<String>, k: usize) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for word in words {
        *counts.entry(word).or_insert(0) += 1;
    }
    let mut ranked: Vec<(usize, String)> = counts.into_iter().map(|(w, c)| (c, w)).collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().take(k).map(|(_, w)| w).collect()
}
```

</details>

#### What it costs
Counting is `O(n)`. Ranking `u` distinct words is `O(u log k)` with the heap, `O(u log u)` with a full sort, and the
difference only shows when `k ≪ u`. For a stream too large for memory, a count-min sketch plus a heap gives
approximate heavy hitters in fixed space. In C++, `unordered_map<string, int>` and `std::partial_sort` with a comparator
on `(count desc, word asc)` are the direct translation.

#### Pitfalls
- `Counter.most_common(k)`: it breaks ties by first appearance, not by string order.
- A heap of `(count, word)` pairs as a max-heap by negation, popping `k` times, and forgetting that the tie-break must
  then be on the word **ascending**.
- Returning `(word, count)` pairs instead of words.
