# How many stages fit?

A Hopper GEMM block uses a `128 × 128` output tile with `BK = 64` and FP16 operands. One pipeline stage holds a
`128 × 64` tile of A and a `64 × 128` tile of B. A block may use up to 227 KB of shared memory on H100 (1 KB = 1024
bytes). How many whole stages fit?
