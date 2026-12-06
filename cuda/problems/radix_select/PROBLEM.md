# Radix select

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Top-k per row](#/gym/gpu/top_k) in the CUDA kernels lab.

Find the `k`-th largest key without sorting. `keys` are integers in `[0, 2**bits)`; `k = 1` asks for the largest;
`bits` is a multiple of `digit_bits`; `1 ≤ k ≤ len(keys)`.

Work from the most significant digit down. In each pass, histogram the current digit of the **candidates** (at first
all keys). Walk the buckets from the highest digit down: while a bucket holds fewer than `k` keys, subtract its count
from `k` and move on; the first bucket that holds at least `k` keys contains the answer. Its keys become the
candidates of the next pass.

Return `[value, sizes]`: the `k`-th largest key, and the number of candidates left after each pass.

Example: `solve([9, 3, 12, 7, 12, 1], 3, 4, 2)` → `[9, [1, 1]]`. Top digits are 2, 0, 3, 1, 3, 0; bucket 3 holds two
keys (fewer than 3, so `k` becomes 1), bucket 2 holds one: the candidate is 9.
