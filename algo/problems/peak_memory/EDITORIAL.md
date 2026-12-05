#### The idea
A sweep over events. Live memory is a running sum that changes only at allocation starts (`+size`) and ends (`-size`). Sort the events, walk them in time order, and after applying every event at a time `t`, the sum is exactly what is live at `t`.

#### A solution
```python
def solve(allocs):
    events = []
    for start, end, size in allocs:
        events.append((start, size))
        events.append((end, -size))
    events.sort()
    live = peak = peak_time = 0
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] == t:   # everything that happens at t
            live += events[i][1]
            i += 1
        if live > peak:
            peak, peak_time = live, t
    return [peak, peak_time]
```

Grouping by time makes the order of events inside a group irrelevant. If you prefer one event at a time, sort frees before allocations at equal times (for example with a key `(time, size_sign)`); otherwise a buffer freed at `t` and one allocated at `t` are briefly counted together and the peak is too high.

#### What it costs
`O(n log n)` for sorting `2n` events, `O(n)` for the sweep. This is the same sweep that answers "how many meetings at once" or "how many GPUs does this schedule need", with a weight on each interval. Real memory planners (activation checkpointing, the PyTorch caching allocator's peak statistics) reason about exactly this curve.

#### Pitfalls
- Comparing with the peak after each single event: an allocation at `t` processed before a free at `t` creates a peak that never existed.
- Updating with `>=`: you report the last time the peak is reached, not the first.
- Counting buffers instead of bytes.
