# Split a merge with merge path

`a` and `b` are sorted lists. In the **stable merge** of the two (when elements are equal, the one from `a` comes
first), the first `diag` output elements are some prefix `a[:i]` and some prefix `b[:j]` with `i + j = diag`.

Return `[i, j]`, found with a binary search over `i` in `O(log(min(len(a), len(b))))` steps rather than by merging.
`0 ≤ diag ≤ len(a) + len(b)`.

Example: `solve([1, 3, 5, 7], [2, 4, 6, 8], 4)` → `[2, 2]` (the first four merged elements are 1, 2, 3, 4).
`solve([2, 2], [2, 2], 3)` → `[2, 1]`: on ties `a` goes first.
