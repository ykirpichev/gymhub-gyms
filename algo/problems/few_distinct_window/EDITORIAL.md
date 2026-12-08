#### The idea
This is the template for "the longest window that satisfies a condition", when the condition survives shrinking:

1. Extend the window to the right.
2. While it breaks the condition, shrink it from the left.
3. It now satisfies the condition: update the answer.

Here the condition is "at most `k` distinct experts", and a dictionary of counts tracks the distinct experts in the
window in `O(1)` per step: an expert enters the set when its count goes from 0 to 1 and leaves when it returns to 0.

#### A solution
```python
def solve(experts, k):
    count = {}
    best = 0
    l = 0
    for r, e in enumerate(experts):
        count[e] = count.get(e, 0) + 1
        while len(count) > k:
            old = experts[l]
            count[old] -= 1
            if count[old] == 0:
                del count[old]
            l += 1
        best = max(best, r - l + 1)
    return best
```

<details><summary>The same in C++</summary>

```cpp
#include <unordered_map>
#include <vector>
using namespace std;

// Sliding window with a count per expert; shrink from the left while more than k are inside.
int solve(vector<int>& experts, int k) {
    unordered_map<int, int> count;
    int best = 0;
    size_t l = 0;
    for (size_t r = 0; r < experts.size(); ++r) {
        ++count[experts[r]];
        while ((int)count.size() > k) {
            auto it = count.find(experts[l++]);
            if (--it->second == 0) count.erase(it);
        }
        best = max(best, int(r - l + 1));
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::HashMap;

// Sliding window with a count per expert; shrink from the left while more than k are inside.
pub fn solve(experts: Vec<i64>, k: usize) -> usize {
    let mut count: HashMap<i64, usize> = HashMap::new();
    let (mut best, mut l) = (0usize, 0usize);
    for r in 0..experts.len() {
        *count.entry(experts[r]).or_insert(0) += 1;
        while count.len() > k {
            let old = experts[l];
            let c = count.get_mut(&old).unwrap();
            *c -= 1;
            if *c == 0 {
                count.remove(&old);
            }
            l += 1;
        }
        best = best.max(r - l + 1);
    }
    best
}
```

</details>

#### What it costs
`O(n)` time: each token enters and leaves the window once. `O(k)` memory for the counter. Recomputing the distinct
set for every window is `O(n²)` or worse.

#### Pitfalls
- Forgetting to delete keys whose count reached zero, so `len(count)` never shrinks.
- Updating the best length while the window is still invalid (before the shrink loop finishes).
- Shrinking only one step with `if`: correct here, because one new expert can add at most one key, but the `while`
  is the habit that stays right when the condition changes.

#### Follow-ups
- The number of windows with **exactly** `k` distinct experts: `at_most(k) − at_most(k − 1)`, where `at_most` counts
  valid windows by adding `r − l + 1` for each `r`.
- The longest run in which no expert appears more than twice.
