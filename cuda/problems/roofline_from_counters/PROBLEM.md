# A roofline point from raw counters

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

`ncu --page raw` gives counters by name. For one kernel you get a dict `metrics` with these keys (all numbers):

- `"dram__bytes_read.sum"`, `"dram__bytes_write.sum"`: bytes moved to and from device memory,
- `"smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"`, `"smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"`,
  `"smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"`: FP32 add, multiply and fused multiply-add operations
  (one per thread that executed one),
- `"gpu__time_duration.sum"`: the kernel's duration in nanoseconds.

With FLOPs = fadd + fmul + 2 × ffma and bytes = read + write (always more than 0), and the GPU's peaks
`peak_gflops` (GFLOP/s) and `peak_gbps` (GB/s), return
`[intensity, achieved_gflops, attainable_gflops, bound, percent_of_roof]`:

- `intensity`: FLOPs per byte,
- `achieved_gflops`: FLOPs divided by the duration, in GFLOP/s (FLOPs per nanosecond is exactly GFLOP/s),
- `attainable_gflops`: the roof at this intensity, `min(peak_gflops, peak_gbps × intensity)`,
- `bound`: `"memory"` when `peak_gbps × intensity < peak_gflops`, otherwise `"compute"`,
- `percent_of_roof`: `100 × achieved_gflops / attainable_gflops`.

Example: 1,000,000 bytes read, 0 written, 250,000 FMAs, nothing else, 1,000 ns, on a GPU with peaks 60,000 GFLOP/s
and 3,000 GB/s: intensity 0.5, achieved 500 GFLOP/s, attainable 1,500, `"memory"`, 33.33%.
