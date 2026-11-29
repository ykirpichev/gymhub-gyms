#### Idea
A set is a small list kept in recency order. A hit moves the line to the most-recent end; a miss appends it and, if the
set is over capacity, drops the least-recent end.

#### What the model explains
- **Capacity misses**: a working set larger than the cache misses every time it is swept (the fourth test). Tiling
  exists to shrink the working set of the inner loops below the cache (or below shared memory).
- **Conflict misses**: addresses a multiple of `line × sets` apart share a set. Power-of-two matrix sizes and
  strides hit this; one extra way, or a non-power-of-two leading dimension, fixes it.
- **Recency**: the order of tiles decides what is still cached. Grouped tile order in a GEMM keeps the tiles of B that
  the next blocks need among the most recently used lines of L2.

#### Pitfalls
- Forgetting to refresh recency on a hit: that is FIFO, not LRU.
- Using the byte address, not the line number, to pick the set.
