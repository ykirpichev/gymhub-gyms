#### Idea
A filter and a group-by. It is the core of every "top kernels" table, from `nsys stats`' `cuda_gpu_kern_sum` to the
PyTorch profiler's own `key_averages()`, and worth having as ten lines of your own: you can run it on traces from
two versions of your code and diff the results.

#### Why count matters as much as total
`add` appearing 3,000 times at 2 µs each is a launch-overhead problem (fuse it); `gemm` appearing once at 6 ms is a
kernel problem (tune it, or check its dtype). The same total time calls for different fixes.

#### Pitfalls
- Counting `cpu_op` or `cuda_runtime` events: those are CPU-side spans, and `aten::mm` would double count its kernel.
- Events without `"dur"` (instant events, flow arrows): skip them rather than crash.
