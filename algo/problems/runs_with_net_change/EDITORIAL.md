#### The idea
Let `P[i]` be the sum of the first `i` changes, with `P[0] = 0`. A run `l..r` sums to `k` exactly when

$$P_{r+1} - P_l = k \iff P_l = P_{r+1} - k.$$

So the runs ending at `r` correspond one to one with earlier prefix values equal to `P[r + 1] - k`. A dictionary that
counts how often each prefix value has appeared answers that in `O(1)`.

The empty prefix `P[0] = 0` must be in the dictionary before the loop starts; it stands for runs that begin at index 0.

#### A solution
```python
def solve(deltas, k):
    seen = {0: 1}           # the empty prefix
    prefix = 0
    runs = 0
    for d in deltas:
        prefix += d
        runs += seen.get(prefix - k, 0)
        seen[prefix] = seen.get(prefix, 0) + 1
    return runs
```

<details><summary>The same in C++</summary>

```cpp
#include <unordered_map>
#include <vector>
using namespace std;

// A run (l, r) sums to k when prefix[r+1] - prefix[l] == k: count earlier prefixes equal to prefix - k.
long long solve(vector<int>& deltas, long long k) {
    unordered_map<long long, long long> seen;
    seen.reserve(2 * deltas.size() + 1);
    seen[0] = 1;
    long long prefix = 0, runs = 0;
    for (int d : deltas) {
        prefix += d;
        auto it = seen.find(prefix - k);
        if (it != seen.end()) runs += it->second;
        ++seen[prefix];
    }
    return runs;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::HashMap;

// A run (l, r) sums to k when prefix[r+1] - prefix[l] == k: count earlier prefixes equal to prefix - k.
pub fn solve(deltas: Vec<i64>, k: i64) -> i64 {
    let mut seen: HashMap<i64, i64> = HashMap::with_capacity(2 * deltas.len() + 1);
    seen.insert(0, 1);
    let (mut prefix, mut runs) = (0i64, 0i64);
    for d in deltas {
        prefix += d;
        runs += seen.get(&(prefix - k)).copied().unwrap_or(0);
        *seen.entry(prefix).or_insert(0) += 1;
    }
    runs
}
```

</details>

#### What it costs
`O(n)` expected time and `O(n)` memory. All pairs `(l, r)` with a running sum is `O(n²)`.

#### Pitfalls
- Forgetting `seen[0] = 1`, which misses every run that starts at the first evaluation.
- Updating `seen[prefix]` **before** the lookup: with `k = 0` the run would match itself and count an empty run.
- Reaching for a sliding window. It needs the window sum to move monotonically with its ends, which only holds for
  non-negative values.

#### Follow-ups
- The longest run with net change `k`: store the **first** index at which each prefix value appears instead of a count.
- Runs whose sum is divisible by `m`: key the dictionary by `prefix % m`.
