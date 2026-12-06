# One pass of a radix sort

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Sort](#/gym/gpu/sort) in the CUDA kernels lab.

Implement one pass of a least-significant-digit radix sort on non-negative integer `keys`. The digit of a key is
`(key >> shift) & (2**bits - 1)`.

1. `counts`: the histogram of the digits (a list of `2**bits` numbers).
2. `offsets`: the exclusive prefix sum of `counts` (where each bucket starts).
3. `out`: the keys scattered to their buckets, keeping the input order inside each bucket (a stable pass).

Return `[counts, offsets, out]`.

Example: `solve([5, 2, 7, 0, 6, 3], 0, 1)`: the digits (lowest bit) are 1, 0, 1, 0, 0, 1 → counts `[3, 3]`, offsets
`[0, 3]`, out `[2, 0, 6, 5, 7, 3]`.
