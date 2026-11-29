# Port a GEMM from Ampere to Hopper

You maintain an Ampere FP16 GEMM: 128 × 128 block tiles, `cp.async` with two stages, `ldmatrix` + `mma.sync`, all warps
doing the same work, `__syncthreads()` between stages. Describe how you would port it to Hopper to approach cuBLAS:
what replaces each mechanism, how the block's warps are organized, how you choose the number of stages and the
register allocation, what clusters add, and how you would verify correctness and find the remaining bottleneck.
