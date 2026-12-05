#### The idea
Sort by start time and merge as you go. A sorted kernel either overlaps or touches the span being built (extend it), or it begins after it ends (close the span, measure the gap). Every busy span and every gap is seen exactly once.

#### A solution
```python
def solve(kernels):
    if not kernels:
        return [0, 0]
    spans = sorted(kernels)
    busy = gap = 0
    cur_start, cur_end = spans[0]
    for start, end in spans[1:]:
        if start <= cur_end:              # overlaps or touches: same busy span
            cur_end = max(cur_end, end)
        else:                             # idle from cur_end to start
            busy += cur_end - cur_start
            gap = max(gap, start - cur_end)
            cur_start, cur_end = start, end
    busy += cur_end - cur_start
    return [busy, gap]
```

#### What it costs
`O(n log n)` for the sort and `O(n)` for the sweep, with `O(n)` extra memory for the sorted copy. This is the computation behind "GPU utilization" in a trace viewer. The gaps are the interesting part when you profile a training step: a long gap between kernels usually means the CPU, the data loader or a synchronization is the bottleneck, not the GPU.

#### Pitfalls
- `max(cur_end, end)`, not `end`: a short kernel inside a long one must not shrink the span.
- Using `<` instead of `<=`: touching kernels would produce a gap of length 0, which is harmless here but wrong if you also count gaps.
- Summing `end - start` per kernel: overlapping kernels get counted twice.
