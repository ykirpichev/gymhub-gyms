## Hint 1

Track the current size. In eager mode every op is a kernel; add its reads and writes.

## Hint 2

For the fused version, split `ops` on `"break"`; each non-empty group reads `size * nbytes`, updates the size through its ops, then writes `size * nbytes`.
