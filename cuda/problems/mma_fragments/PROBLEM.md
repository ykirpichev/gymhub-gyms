# Who holds which element?

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. The CUDA kernels for this track are in the CUDA kernels lab, starting with [MoE grouped matmul](#/gym/gpu/moe_matmul).

For `mma.sync.aligned.m16n8k16` with 16-bit inputs, each lane of the warp holds 8 elements of A (16 × 16), 4 elements
of B (16 × 8) and 4 elements of the FP32 accumulator C (16 × 8). With `group = lane // 4` and `t = lane % 4`, element
`i` of each fragment sits at:

| Fragment | Row | Column |
|---|---|---|
| A, `i = 0 … 7` | `group`, plus 8 when `i` is 2, 3, 6 or 7 | `2 * t + (i & 1)`, plus 8 when `i ≥ 4` |
| B, `i = 0 … 3` | `2 * t + (i & 1)`, plus 8 when `i ≥ 2` | `group` |
| C, `i = 0 … 3` | `group`, plus 8 when `i ≥ 2` | `2 * t + (i & 1)` |

Return `[a, b, c]` for the given `lane` (0 to 31): three lists of `[row, column]` pairs, in order of `i`.

Example: `solve(5)` (group 1, `t = 1`) →
`[[[1, 2], [1, 3], [9, 2], [9, 3], [1, 10], [1, 11], [9, 10], [9, 11]], [[2, 1], [3, 1], [10, 1], [11, 1]], [[1, 2], [1, 3], [9, 2], [9, 3]]]`.
