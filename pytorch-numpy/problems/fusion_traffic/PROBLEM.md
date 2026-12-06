# How many bytes does fusion save?

Elementwise operations are memory-bound: each one reads its input from GPU memory and writes its output back, and the arithmetic is nearly free. Fusion runs a whole chain in one kernel that reads once and writes once.

A chain of operations runs on a tensor of `n` elements of `nbytes` bytes each. `ops` is a list of:

- `"pointwise"`: one elementwise operation. In eager mode it is one kernel that reads and writes the whole current tensor.
- `"reduce"`: a full reduction to one element. In eager mode it is one kernel that reads the current tensor and writes one element. After it, the current tensor has 1 element.
- `"break"`: something the compiler cannot fuse across (a graph break, or an operation that must be its own kernel boundary). In eager mode it costs nothing.

Fused, the operations between breaks form groups (empty groups are dropped). Each group is one kernel that reads its input once and writes its final output once. Inside a group, sizes change as in eager mode.

Write `solve(n, nbytes, ops)` that returns `[eager_kernels, eager_bytes, fused_kernels, fused_bytes]`.

```
solve(1000, 4, ["pointwise", "pointwise", "pointwise"])  ->  [3, 24000, 1, 8000]
```

#### What interviewers look for

- Recognizing elementwise chains (bias, activation, dropout, residual add) as memory-bound, so bytes moved predict time.
- Seeing that a graph break in the middle costs a full extra round trip to memory.

#### Follow-ups

- Layer norm is a reduction and two elementwise passes. How much traffic does fusing it save?
- Why can't a matmul simply be fused with everything around it? (It can take an epilogue; Inductor and cuBLASLt do this.)
- At 2 TB/s, how long does one pass over a 1 GB activation take?
