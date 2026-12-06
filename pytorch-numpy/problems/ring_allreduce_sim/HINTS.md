## Hint 1

Chunk `k` of a buffer is `buf[k * c:(k + 1) * c]` with `c = len(buf) // p`. Collect all `(destination, k, values)` of a step first, then apply them.

## Hint 2

For step `s`, the phase is reduce-scatter if `s < p − 1`; otherwise use `t = s − (p − 1)`.
