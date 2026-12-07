# Stages of a prefetch pipeline

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Model a GEMM main loop that prefetches tiles with asynchronous copies. There are `tiles` tiles to process in order and
`stages` shared-memory buffers.

- **Loads** run one at a time, in tile order; each takes `load` time units. The load of tile `t` starts as soon as the
  previous load has finished **and** a buffer is free. Tile `t` reuses the buffer of tile `t - stages`, which is free
  when the math on tile `t - stages` has finished (the first `stages` tiles find free buffers).
- **Math** runs one tile at a time, in order; each takes `math` units. The math on tile `t` starts when its load has
  finished and the math on tile `t - 1` has finished.

Return the time at which the math on the last tile finishes (0 if there are no tiles).

Example: `solve(4, 3, 2, 1)` is `20` (one buffer: load and math alternate, 4 × 5). `solve(4, 3, 2, 2)` is `14`:
loads end at 3, 6, 9, 12 and the math hides behind them. `solve(4, 2, 3, 2)` is also `14`: now the math sets the pace,
2 + 4 × 3.
