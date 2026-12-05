# Hints for Peak memory in any window (sparse table)

## Hint 1

Answering by scanning each window costs `O(n)` per query: `4·10^10` steps for the benchmark. The data never changes, so spend `O(n log n)` once on preprocessing.

## Hint 2

Level 0 is `mem` itself. Level `k` holds maxima of windows of length `2^k`, built from two halves of level `k-1`. In Python one level is a single expression: `list(map(max, prev[:-half], prev[half:]))`, where `half = 2^(k-1)`.

## Hint 3

For a query, `k = (r - l + 1).bit_length() - 1`, and the answer is `max(table[k][l], table[k][r - 2^k + 1])`. Overlap is fine because `max(x, x) = x`; it would double-count for `sum`.
