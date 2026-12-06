#### The idea
This is a BFS on a graph with up to `n · max(reach)` edges, done in `O(n)` by noticing that every BFS layer is a
contiguous range of nodes. If `0..end` are reachable within `h` hops, then within `h + 1` hops you can reach
`0..far`, where `far` is the largest `i + reach[i]` over `i <= end`.

So one left-to-right scan keeps `end` and `far`. Crossing `end` means using one more hop, and the new block ends at
`far`. If at that moment `far` is not beyond `end`, no node past `end` can ever be reached.

The greedy reading: at each hop, among all nodes in the current reachable block, pick the one that lets you get
farthest. You never need to know which node that was, only how far it reaches.

#### A solution
```python
def solve(reach):
    n = len(reach)
    hops = 0
    end = 0          # last node reachable with `hops` hops
    far = 0          # farthest node reachable with `hops + 1` hops
    for i in range(n - 1):
        far = max(far, i + reach[i])
        if i == end:
            if far <= i:
                return -1                  # stuck: nothing reaches past i
            hops += 1
            end = far
            if end >= n - 1:
                return hops
    return hops
```

#### What it costs
`O(n)` time, `O(1)` memory. A BFS that enumerates every edge is `O(n · max reach)`; a DP that tries every next node is
the same.

#### Pitfalls
- Looping to `n - 1` inclusive and counting a hop out of the last node.
- Missing the unreachable case: `far` stops growing at a run of zeros.
- Returning 1 for `n = 1`: the message is already there.

#### Follow-ups
- Return the actual path: remember, for each block, which node produced `far`.
- Forwarding costs differ per hop: the greedy no longer applies; use Dijkstra, or a monotonic deque when costs depend
  only on the source node.
