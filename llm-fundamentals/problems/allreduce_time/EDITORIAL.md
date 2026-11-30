#### Approach

Each of the `2(g − 1)` steps costs one latency plus one chunk. Two regimes follow: for large buffers the bandwidth term
`2(g − 1)/g · S / bw` dominates and barely depends on `g`; for small ones the latency term `2(g − 1) · latency` grows
linearly with the ring and dominates (the third test: tens of milliseconds to move one kilobyte). NCCL switches to tree
algorithms for small messages and large `g` for that reason, and frameworks bucket many small gradients into large
buffers.

**Interview focus:** bandwidth-bound versus latency-bound collectives, and why bucketing helps.
