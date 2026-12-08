#### The idea
A **variable-size window** keeps two indices, `l` and `r`, and the sum of `tokens[l..r]`.

- Move `r` right one step at a time and add the new value.
- While the window's sum is at least the target, it is a candidate: record its length, then drop `tokens[l]` and move
  `l` right to look for a shorter one.

Why is it safe never to move `l` back? Every value is positive, so for a fixed `r` the sum of `tokens[l..r]` falls as
`l` grows. When the loop moves `l` past some index `i`, the window `[i + 1, r]` already reached the target, so any window
`[i, r']` with `r' >= r` is longer than a window we have already recorded: none of them can be the answer. Both pointers
only move forward, so the loop does at most `2n` steps.

```mermaid
flowchart LR
    G["grow: add tokens[r]"] --> C{"sum >= target?"}
    C -- yes --> R["record r - l + 1, drop tokens[l], l += 1"] --> C
    C -- no --> N["r += 1"] --> G
```

#### A solution
```python
def solve(tokens, target):
    best = 0
    total = 0
    l = 0
    for r, t in enumerate(tokens):
        total += t
        while total >= target:
            length = r - l + 1
            if best == 0 or length < best:
                best = length
            total -= tokens[l]
            l += 1
    return best
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Sliding window: grow on the right; while the window reaches the target, record it and shrink.
int solve(vector<int>& tokens, long long target) {
    int best = 0;
    long long total = 0;
    size_t l = 0;
    for (size_t r = 0; r < tokens.size(); ++r) {
        total += tokens[r];
        while (total >= target) {
            int len = r - l + 1;
            if (best == 0 || len < best) best = len;
            total -= tokens[l++];
        }
    }
    return best;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Sliding window: grow on the right; while the window reaches the target, record it and shrink.
pub fn solve(tokens: Vec<i64>, target: i64) -> usize {
    let (mut best, mut total, mut l) = (0usize, 0i64, 0usize);
    for r in 0..tokens.len() {
        total += tokens[r];
        while total >= target {
            if best == 0 || r - l + 1 < best {
                best = r - l + 1;
            }
            total -= tokens[l];
            l += 1;
        }
    }
    best
}
```

</details>

#### What it costs
`O(n)` time and `O(1)` extra memory. All starts and ends is `O(n²)`; prefix sums plus a binary search per end is
`O(n log n)`.

#### Pitfalls
- Recording the length **after** shrinking past the target, which reports a window that no longer qualifies.
- Using `if` instead of `while` for the shrink step: one value removed per step is not enough when a big batch arrives.
- Applying the same window to inputs with negative values. It breaks: shrinking can raise the sum. Negative values need
  prefix sums with a monotonic deque instead.

#### Follow-ups
- The longest run whose sum stays **at most** a budget (the mirror image, also a sliding window).
- What changes if some batches can be empty (`tokens[i] = 0`)? (Nothing; the sums are still monotone.)
