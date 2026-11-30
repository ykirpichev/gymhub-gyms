## Hint 1

`np.repeat(k, Hq // G, axis=0)` expands the key/value heads to one per query head.

## Hint 2

Mask with a large negative number (or `-inf`) above the diagonal before the softmax; subtract the row maximum.
