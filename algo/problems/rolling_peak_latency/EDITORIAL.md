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

#### What it costs
`O(n)` time: each index enters the deque once and leaves it at most once, so the inner loops do `O(n)` work in total. Memory is `O(w)` for the deque, where `w` is the largest number of samples in one window. A heap of `(-latency, time)` with lazy deletion also works in `O(n log n)`. The deque is the standard tool for running maxima and minima: rolling p100 latency, the highest loss in the last N steps, or the min-queue inside some dynamic programs.

#### Pitfalls
- Evicting by count instead of by time: the window is defined in seconds, so its size varies.
- Using `<` instead of `<=` for expiry: the window is `(t - window, t]`, so a sample exactly `window` seconds old has left.
- Popping the back only while it is strictly smaller: equal values are kept, which is still correct, but the deque grows larger on flat data.
