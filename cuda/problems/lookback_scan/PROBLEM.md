# Decoupled look-back

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Prefix sum](#/gym/gpu/prefix_sum) in the CUDA kernels lab.

Simulate the look-back of a single-pass scan. The array is cut into tiles; `aggregates[i]` is the sum of tile `i`.
`status` is a string with one letter per tile, the state that tile has published when later tiles look at it:

- `"A"`: only its aggregate is available.
- `"P"`: its inclusive prefix (the sum of tiles `0 … i`) is available.

Tile `i` finds its **exclusive prefix** (the sum of tiles `0 … i − 1`) by walking back from tile `i − 1`: at an `A` tile
it adds the aggregate and keeps walking; at a `P` tile it adds that tile's inclusive prefix and stops. It also stops
after tile 0.

Return `[prefixes, looks]`: each tile's exclusive prefix, and how many predecessor tiles it inspected.

Example: `solve([4, 1, 3, 2, 5], "PAAPA")` → `[[0, 4, 5, 8, 10], [0, 1, 2, 3, 1]]`. Tile 3 inspects tiles 2 (A), 1 (A) and
0 (P); tile 4 inspects only tile 3, whose published prefix is 10.
