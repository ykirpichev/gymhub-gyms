# Slice a tile out of a layout

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

In CuTe, a block finds its part of a matrix with `local_tile`. Model the two-dimensional case. A matrix has shape
`[M, N]` and strides `[sm, sn]` (so element `(i, j)` is at offset `i * sm + j * sn`). It is cut into tiles of
`[tm, tn]` elements, and tile `(a, b)` covers rows `a * tm …` and columns `b * tn …`. Tiles at the right and bottom
edges may be partial.

Return `[offset, shape, stride]` for tile `(a, b)`:

- `offset`: the offset of the tile's first element;
- `shape`: `[rows, cols]` actually inside the matrix (0 or more);
- `stride`: the strides to use **inside** the tile.

Example: `solve([8, 12], [12, 1], [4, 4], [1, 2])` (row-major 8 × 12, tiles of 4 × 4) → `[56, [4, 4], [12, 1]]`.
