# Banks for any element size

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Generalize the bank-conflict rule to any element size. Each lane of a warp reads `size` bytes of shared memory starting
at its byte address in `addresses` (up to 32 entries). A read touches every 4-byte word it overlaps: words
`a // 4` to `(a + size - 1) // 4`. Word `k` is in bank `k % 32`.

Return the number of passes the access takes: the largest number of **distinct** words asked of any one bank (0 for
an empty list).

Example: 32 lanes reading consecutive `double`s, `addresses = [0, 8, …, 248]`, `size = 8`: words 0 to 63, two per bank
→ `2`. Thirty-two consecutive `char`s (`size = 1`) touch words 0 to 7 → `1`.
