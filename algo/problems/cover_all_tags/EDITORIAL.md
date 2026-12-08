#### The idea
Checking "does this window contain every required tag?" from scratch costs `O(m)` per window. Instead, keep a running
account:

- `need[tag]`: how many more copies the window needs (negative means a surplus);
- `missing`: how many required copies are still absent, the sum of the positive `need` values.

Adding or removing one event changes one `need` entry and possibly `missing` by one, in `O(1)`. The window covers the
requirement exactly when `missing == 0`.

Then the same grow-and-shrink loop as the other window problems, but with the shrink step on **valid** windows: the
goal is the shortest window that satisfies the condition, so shrink while it stays satisfied.

```mermaid
flowchart LR
    A["add events[r]"] --> B{"missing == 0?"}
    B -- yes --> C["record r - l + 1; remove events[l]; l += 1"] --> B
    B -- no --> D["r += 1"] --> A
```

#### A solution
```python
from collections import Counter


def solve(events, required):
    need = Counter(required)
    missing = len(required)
    best = -1
    l = 0
    for r, tag in enumerate(events):
        if need[tag] > 0:
            missing -= 1
        need[tag] -= 1
        while missing == 0:
            if best == -1 or r - l + 1 < best:
                best = r - l + 1
            old = events[l]
            need[old] += 1
            if need[old] > 0:
                missing += 1
            l += 1
    return best
```

<details><summary>The same in C++</summary>

```cpp
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;

// need[tag] counts how many more of each tag the window still needs (negative: spare copies).
// Grow on the right; while nothing is missing, record the window and shrink from the left.
int solve(vector<string>& events, vector<string>& required) {
    unordered_map<string, int> need;
    for (auto& tag : required) ++need[tag];
    int missing = required.size(), best = -1;
    size_t l = 0;
    for (size_t r = 0; r < events.size(); ++r) {
        if (need[events[r]]-- > 0) --missing;
        while (missing == 0) {
            int len = r - l + 1;
            if (best == -1 || len < best) best = len;
            if (++need[events[l++]] > 0) ++missing;
        }
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::HashMap;

// need[tag] counts how many more of each tag the window still needs (negative: spare copies).
// Grow on the right; while nothing is missing, record the window and shrink from the left.
pub fn solve(events: Vec<String>, required: Vec<String>) -> i64 {
    let mut need: HashMap<&str, i64> = HashMap::new();
    for tag in &required {
        *need.entry(tag.as_str()).or_insert(0) += 1;
    }
    let (mut missing, mut best, mut l) = (required.len() as i64, -1i64, 0usize);
    for r in 0..events.len() {
        let n = need.entry(events[r].as_str()).or_insert(0);
        if *n > 0 {
            missing -= 1;
        }
        *n -= 1;
        while missing == 0 {
            let len = (r - l + 1) as i64;
            if best == -1 || len < best {
                best = len;
            }
            let n = need.get_mut(events[l].as_str()).unwrap();
            *n += 1;
            if *n > 0 {
                missing += 1;
            }
            l += 1;
        }
    }
    best
}
```

</details>

#### What it costs
`O(n + m)` time, `O(distinct tags)` memory. Re-checking each window is `O(n² · m)` or `O(n · m)` with a smarter scan.

#### Pitfalls
- Decrementing `missing` for every occurrence of a required tag, including surplus copies. Only a copy that was still
  needed (`need > 0` before the decrement) counts.
- Treating `required` as a set and losing its repeats.
- Recording the length after removing `events[l]`, when the window may already be invalid.

#### Follow-ups
- Return the window's start and end, earliest first on ties.
- The required tags must appear **in order** (a subsequence): the window then needs a different technique, a DP or a
  forward/backward scan per start.
