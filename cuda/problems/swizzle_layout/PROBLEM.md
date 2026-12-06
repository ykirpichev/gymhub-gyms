# Plain, padded or swizzled

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

A tile of floats with 32 columns is stored in shared memory with one of three layouts. Element `(r, c)` lives in word:

- `"plain"`: `32 * r + c`
- `"pad"`: `33 * r + c` (each row padded by one word)
- `"xor"`: `32 * r + (c ^ (r % 32))` (`^` is bitwise XOR)

`coords` lists the `[r, c]` element that each lane of a warp reads (up to 32 lanes). Return the conflict degree of the
access under `layout`: the largest number of distinct words in one bank (bank = `word % 32`).

Example: reading column 5 of rows 0 to 31, `coords = [[0, 5], [1, 5], …, [31, 5]]`: `"plain"` → `32`, `"pad"` → `1`,
`"xor"` → `1`.
