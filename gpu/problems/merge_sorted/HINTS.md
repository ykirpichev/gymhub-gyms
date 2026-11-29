# Hints for merge_sorted

Each `## Hint` section is revealed one at a time by `gpu-gym hint merge_sorted`.

## Hint 1

Start with ranking: launch `NA + NB` threads. Thread `t < NA` handles `A[t]`: binary-search `B` for the number of elements strictly smaller than `A[t]` (a lower bound) and write `C[t + that]`. Thread `t >= NA` handles `B[t - NA]`: count the elements of `A` that are smaller **or equal** (an upper bound) and write `C[(t - NA) + that]`. Lower bound on one side and upper bound on the other is what keeps equal values from colliding.

## Hint 2

For merge path, write a `__device__ int split(const float* A, int NA, const float* B, int NB, long long d)` with the diagonal binary search from the statement. It returns `i`; then `j = d - i`. Check it by hand on the example: `d = 3` gives `i = 1` (the first three outputs are 1, 2, 2.5).

## Hint 3

Each thread owns outputs `[d0, d1)` with `d0 = t * CHUNK` and `d1 = min(d0 + CHUNK, NA + NB)`. It computes `i = split(d0)`, `j = d0 - i`, then loops `for (d = d0; d < d1; d++)`: take `A[i++]` if `j == NB` or (`i < NA` and `A[i] <= B[j]`), otherwise `B[j++]`. Only the start of the chunk needs a search.

## Hint 4

A chunk of 32 to 128 outputs per thread balances the cost of the search (about 24 probes into each array) against the sequential loop. The probes of the binary search are the uncoalesced part: neighbouring threads search nearby diagonals, so their early probes hit the same sectors, which the caches absorb.
