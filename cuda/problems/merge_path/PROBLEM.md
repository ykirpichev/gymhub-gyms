# Split a merge with merge path

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Merge two sorted arrays](#/gym/gpu/merge_sorted) in the CUDA kernels lab.

`a` and `b` are sorted lists. In the **stable merge** of the two (when elements are equal, the one from `a` comes
first), the first `diag` output elements are some prefix `a[:i]` and some prefix `b[:j]` with `i + j = diag`.

Return `[i, j]`, found with a binary search over `i` in `O(log(min(len(a), len(b))))` steps rather than by merging.
`0 ≤ diag ≤ len(a) + len(b)`.

Example: `solve([1, 3, 5, 7], [2, 4, 6, 8], 4)` → `[2, 2]` (the first four merged elements are 1, 2, 3, 4).
`solve([2, 2], [2, 2], 3)` → `[2, 1]`: on ties `a` goes first.
