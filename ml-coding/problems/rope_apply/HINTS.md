## Hint 1

Build `theta` of length `d/2`, then the angle matrix `positions[:, None] * theta[None, :]` (`T × d/2`).

## Hint 2

Slice the even and odd coordinates with `x[:, 0::2]` and `x[:, 1::2]`, and interleave the results back.
