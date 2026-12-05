# Hints for cross-entropy

Each `## Hint` section is revealed one at a time by `gpu-gym hint cross_entropy`.

## Hint 1

In Triton, loop over the row in chunks of `BLOCK_SIZE` with a vector of running maxima and sums, `m_new = tl.maximum(m, x)`, `s = s * tl.exp(m - m_new) + tl.exp(x - m_new)`, then reduce the vectors at the end. Pad masked lanes with `-float("inf")`.

## Hint 2

A lane that has only seen `-inf` gives `exp(-inf - -inf) = nan`. Use `tl.where` to keep such lanes at zero.

## Hint 3

`targets` are whole numbers stored as floats: convert before using one as an offset.
