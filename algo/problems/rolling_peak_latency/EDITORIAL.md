#### The idea
A monotonic deque. It holds indices of samples that could still be the maximum of some future window, in arrival order, with strictly decreasing latencies. A new sample evicts every weaker sample from the back, because they are both smaller and older. Expired samples leave from the front. The front is always the answer.

#### A solution
```python
from collections import deque


def solve(times, latencies, window):
    out, dq = [], deque()
    for i, (t, lat) in enumerate(zip(times, latencies)):
        while dq and latencies[dq[-1]] <= lat:   # dominated: smaller and older
            dq.pop()
        dq.append(i)
        while times[dq[0]] <= t - window:        # left the window (i itself never does)
            dq.popleft()
        out.append(latencies[dq[0]])
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <deque>
#include <vector>
using namespace std;

// A deque of indices with strictly decreasing latencies: the front is the window's maximum.
// Drop the front once its time falls out of (t - window, t].
vector<int> solve(vector<int>& times, vector<int>& latencies, int window) {
    deque<int> dq;
    vector<int> out;
    out.reserve(times.size());
    for (int i = 0; i < (int)times.size(); ++i) {
        while (!dq.empty() && latencies[dq.back()] <= latencies[i]) dq.pop_back();
        dq.push_back(i);
        while ((long long)times[dq.front()] <= (long long)times[i] - window) dq.pop_front();
        out.push_back(latencies[dq.front()]);
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::collections::VecDeque;

// A deque of indices with strictly decreasing latencies: the front is the window's maximum.
// Drop the front once its time falls out of (t - window, t].
pub fn solve(times: Vec<i64>, latencies: Vec<i64>, window: i64) -> Vec<i64> {
    let mut dq: VecDeque<usize> = VecDeque::new();
    let mut out = Vec::with_capacity(times.len());
    for i in 0..times.len() {
        while let Some(&back) = dq.back() {
            if latencies[back] <= latencies[i] {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(i);
        while times[dq[0]] <= times[i] - window {
            dq.pop_front();
        }
        out.push(latencies[dq[0]]);
    }
    out
}
```

</details>

#### What it costs
`O(n)` time: each index enters the deque once and leaves it at most once, so the inner loops do `O(n)` work in total. Memory is `O(w)` for the deque, where `w` is the largest number of samples in one window. A heap of `(-latency, time)` with lazy deletion also works in `O(n log n)`. The deque is the standard tool for running maxima and minima: rolling p100 latency, the highest loss in the last N steps, or the min-queue inside some dynamic programs.

#### Pitfalls
- Evicting by count instead of by time: the window is defined in seconds, so its size varies.
- Using `<` instead of `<=` for expiry: the window is `(t - window, t]`, so a sample exactly `window` seconds old has left.
- Popping the back only while it is strictly smaller: equal values are kept, which is still correct, but the deque grows larger on flat data.
