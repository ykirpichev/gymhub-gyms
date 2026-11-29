# Hints for nchw_to_nhwc

Each `## Hint` section is revealed one at a time by `gpu-gym hint nchw_to_nhwc`.

## Hint 1

Get a correct version first: one thread per output element. From the flat output index `o`, recover `c = o % C`, `w = (o / C) % W`, `h = (o / (C * W)) % H`, `n = o / (C * W * H)`, and read `X[((n * C + c) * H + h) * W + w]`. Use `size_t` for the flat indices: the benchmark has 25 million elements, which is fine, but your own tests may go past 2³¹ bytes.

## Hint 2

Treat one image as a `C × P` matrix with `P = H * W`, and write the tiled transpose: a 2D grid of blocks over `(P / TILE, C / TILE)` plus `blockIdx.z` (or an outer loop) over images. A block loads `tile[c][p] = X[(n * C + c0 + c) * P + p0 + p]` row by row, calls `__syncthreads()`, and stores `Y[(n * P + p0 + p) * C + c0 + c] = tile[c][p]` with the thread roles swapped. Guard both sides against the ragged edges.

## Hint 3

Declare the tile as `float tile[32][33]`, or store element `(c, p)` at column `p ^ c`, so that reading a column of the tile does not hit one bank 32 times.

## Hint 4

For small `C` (say up to 8), choose a different kernel in `solve`: one thread per pixel, `for (int c = 0; c < C; c++) y[p * C + c] = x[c * P + p];`. Each of the `C` loads is coalesced across the warp, and the stores of a warp cover `32 * C` consecutive floats. No shared memory, no barrier.
