# A small output with a long K

A GEMM with `M = N = 256` and `K = 262,144` runs on an H100 (132 SMs) with a kernel that assigns one block to each
128 × 128 output tile. It reaches a small fraction of the GPU's peak. What is the main reason, and the fix?
