# Stream-K: an equal share for every block

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. The CUDA kernels for this track are in the CUDA kernels lab, starting with [MoE grouped matmul](#/gym/gpu/moe_matmul).

A GEMM has `tiles` output tiles, and each tile needs `iters` MMA iterations along K. Stream-K lines the work up as one
sequence of `tiles × iters` iterations (all of tile 0, then all of tile 1, …) and gives `blocks` blocks equal contiguous
shares: block `g` gets iterations `floor(g × total / blocks)` up to, but not including,
`floor((g + 1) × total / blocks)`.

Return, for each block in order, its list of segments `[tile, first, end]`: the tile, and the half-open range of that
tile's iterations (`0 ≤ first < end ≤ iters`) that the block performs. A block with no work has an empty list.

Example: `solve(3, 4, 2)`: 12 iterations, 6 per block →
`[[[0, 0, 4], [1, 0, 2]], [[1, 2, 4], [2, 0, 4]]]`. Tile 1 is split between the two blocks, so its two partial sums
must be combined afterwards.
