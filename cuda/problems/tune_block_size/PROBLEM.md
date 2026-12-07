# Sweep the launch configuration

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

You are tuning a kernel and have several candidate configurations. Each entry of `configs` is
`[threads, regs, smem]`: threads per block, registers per thread and bytes of shared memory per block. The SM has
limits `max_warps`, `max_blocks`, `regs_per_sm` and `smem_per_sm` (bytes).

For each configuration, with `warps_per_block = ceil(threads / 32)`, the blocks per SM are the minimum of four limits:

- `"warps"`: `max_warps // warps_per_block`
- `"registers"`: `(regs_per_sm // regs_per_warp) // warps_per_block`, where registers are allocated per warp in
  multiples of 256: `regs_per_warp = ceil(regs * 32 / 256) * 256`
- `"smem"`: `smem_per_sm // smem` (no limit when `smem` is 0)
- `"blocks"`: `max_blocks`

Its resident warps are `blocks × warps_per_block`, and its **limiter** is the first of `"warps"`, `"registers"`,
`"smem"`, `"blocks"` (in that order) whose limit equals the minimum.

Return `[best, warps, limiters]`: the index of the configuration with the most resident warps (the earliest on a
tie, `-1` when `configs` is empty), the resident warps of every configuration, and the limiter of every configuration.

Example: `solve([[128, 64, 0], [256, 64, 49152], [1024, 32, 16384]], 64, 32, 65536, 233472)` →
`[2, [32, 32, 64], ["registers", "registers", "warps"]]`.
