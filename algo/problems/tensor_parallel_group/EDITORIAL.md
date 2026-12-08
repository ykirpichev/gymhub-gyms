#### The idea
Every group has a weakest GPU, and the size is `width * free[weakest]`. For a fixed weakest GPU `i`, the best group is the maximal run around `i` in which no GPU has less free memory than `free[i]`. So the answer is among `n` candidates, one per GPU. The boundaries of those runs are the nearest strictly smaller element on each side, which a monotonic stack finds in `O(n)`.

<figure class="diagram"><svg viewBox="0 0 520 190" width="520" role="img" aria-label="Free memory bars with the best group highlighted">
<line x1="20" y1="160" x2="500" y2="160" class="d-line"/>
<rect x="30" y="112" width="60" height="48" class="d-fill"/><text x="60" y="178" class="d-muted" text-anchor="middle">30</text>
<rect x="100" y="48" width="60" height="112" class="d-a"/><text x="130" y="178" class="d-muted" text-anchor="middle">70</text>
<rect x="170" y="32" width="60" height="128" class="d-a"/><text x="200" y="178" class="d-muted" text-anchor="middle">80</text>
<rect x="240" y="40" width="60" height="120" class="d-a"/><text x="270" y="178" class="d-muted" text-anchor="middle">75</text>
<rect x="310" y="128" width="60" height="32" class="d-fill"/><text x="340" y="178" class="d-muted" text-anchor="middle">20</text>
<rect x="380" y="16" width="60" height="144" class="d-fill"/><text x="410" y="178" class="d-muted" text-anchor="middle">90</text>
<line x1="100" y1="48" x2="300" y2="48" class="d-line" stroke-dasharray="4 3"/>
<text x="200" y="20" class="d-text" text-anchor="middle">3 GPUs × 70 = 210</text>
</svg>
<figcaption>GPU 1 (70) is the weakest of the best group; the group stops at the 30 on the left and the 20 on the right.</figcaption></figure>

#### A solution
```python
def solve(free):
    n = len(free)
    left, stack = [0] * n, []
    for i in range(n):
        while stack and free[stack[-1]] >= free[i]:
            stack.pop()
        left[i] = stack[-1] + 1 if stack else 0
        stack.append(i)
    best, stack = None, []
    for i in range(n - 1, -1, -1):
        while stack and free[stack[-1]] >= free[i]:
            stack.pop()
        right = stack[-1] - 1 if stack else n - 1
        stack.append(i)
        k = right - left[i] + 1
        cand = (-free[i] * k, k, left[i])
        if best is None or cand < best:
            best = cand
    if best[0] == 0:
        return [0, 0, 1]
    return [-best[0], best[2], best[1]]
```

<details><summary>The same in C++</summary>

```cpp
#include <tuple>
#include <vector>
using namespace std;

// For each GPU i, the widest run where it is the minimum: nearest smaller on each side with a
// monotonic stack. Candidate size = free[i] * k; ties prefer smaller k, then smaller start.
vector<long long> solve(vector<int>& free) {
    int n = free.size();
    vector<int> left(n), stack;
    for (int i = 0; i < n; ++i) {
        while (!stack.empty() && free[stack.back()] >= free[i]) stack.pop_back();
        left[i] = stack.empty() ? 0 : stack.back() + 1;
        stack.push_back(i);
    }
    stack.clear();
    tuple<long long, long long, long long> best{1, 0, 0};  // (-size, k, start)
    bool have = false;
    for (int i = n - 1; i >= 0; --i) {
        while (!stack.empty() && free[stack.back()] >= free[i]) stack.pop_back();
        int right = stack.empty() ? n - 1 : stack.back() - 1;
        stack.push_back(i);
        long long k = right - left[i] + 1;
        tuple<long long, long long, long long> cand{-(long long)free[i] * k, k, left[i]};
        if (!have || cand < best) best = cand, have = true;
    }
    long long size = -get<0>(best);
    if (size == 0) return {0, 0, 1};
    return {size, get<2>(best), get<1>(best)};
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// For each GPU i, the widest run where it is the minimum: nearest smaller on each side with a
// monotonic stack. Candidate size = free[i] * k; ties prefer smaller k, then smaller start.
pub fn solve(free: Vec<i64>) -> (i64, usize, usize) {
    let n = free.len();
    let mut left = vec![0usize; n];
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..n {
        while stack.last().map_or(false, |&j| free[j] >= free[i]) {
            stack.pop();
        }
        left[i] = stack.last().map_or(0, |&j| j + 1);
        stack.push(i);
    }
    stack.clear();
    let mut best: Option<(i64, usize, usize)> = None; // (-size, k, start)
    for i in (0..n).rev() {
        while stack.last().map_or(false, |&j| free[j] >= free[i]) {
            stack.pop();
        }
        let right = stack.last().map_or(n - 1, |&j| j - 1);
        stack.push(i);
        let k = right - left[i] + 1;
        let cand = (-(free[i] * k as i64), k, left[i]);
        if best.map_or(true, |b| cand < b) {
            best = Some(cand);
        }
    }
    let (neg, k, start) = best.unwrap();
    if neg == 0 {
        return (0, 0, 1);
    }
    (-neg, start, k)
}
```

</details>

Popping on `>=` lets runs of equal values extend over each other, so equal GPUs produce the same window, and the tie rule picks it once.

#### What it costs
`O(n)` time, since every index is pushed and popped once per pass, and `O(n)` memory. This is the "largest rectangle under a histogram" pattern, and it shows up wherever a contiguous block is limited by its weakest member: the widest batch that fits a memory budget, the longest stable window of a metric, or the largest empty rectangle in a binary matrix (run it once per row).

#### Pitfalls
- Stopping the run at an **equal** neighbour on both sides: the window for a plateau is cut short and the best group is missed.
- Forgetting the tie rule: when a GPU is twice as free as its neighbour, one GPU and two GPUs can hold the same model.
- Treating the all-zero row like any other: every window ties at 0, and the rule picks one GPU at index 0.
