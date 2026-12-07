# A GEMM traffic model

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Matrix multiply](#/gym/gpu/matmul) in the CUDA kernels lab.

Count the loads of a two-level tiled GEMM `C[M×N] = A[M×K] × B[K×N]`. Each block computes a `BM × BN` tile of C and
walks K in steps of `BK`; each thread owns a `TM × TN` piece of the block's tile. All dimensions divide evenly.

- **Global loads**: per K step a block loads a `BM × BK` tile of A and a `BK × BN` tile of B.
- **Shared loads**: for each of the `BK` values of `k` in a step, each thread reads `TM` values of A and `TN` values of
  B from shared memory. A block has `(BM / TM) × (BN / TN)` threads.
- **FMAs**: `M × N × K`.

Return `[global_loads, shared_loads, fmas, global_per_fma, shared_per_fma]`, the two ratios rounded to 4 decimals.

Example: `solve(4096, 4096, 4096, 128, 128, 8, 8, 8)` →
`[1073741824, 17179869184, 68719476736, 0.0156, 0.25]`.
