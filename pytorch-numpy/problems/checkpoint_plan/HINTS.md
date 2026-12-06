## Hint 1

Segments are `sizes[s:s + k]` for `s` in `range(0, n, k)`.

## Hint 2

Compare peaks with `<`, not `<=`, while trying `k` in increasing order, so ties keep the smaller `k`.
