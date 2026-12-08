# Hints for The latency histogram of a two-stage pipeline

## Hint 1

Think of `a` and `b` as polynomials. What is `c`?

## Hint 2

Pad to a power of two at least `len(a) + len(b) − 1`. Evaluate both at the roots of unity (forward transform),
multiply pointwise, interpolate (inverse transform: the same with the inverse root, then divide by `n`).

## Hint 3

Iterative transform: reorder by bit-reversed index, then for block sizes `2, 4, ..., n` combine
`u = x[k]`, `v = w^k · x[k + half]` into `u + v` and `u − v`. The root for block size `L` is
`3^((p − 1) / L) mod p`.
