#### Idea
`(m, l, a)` with this merge is a monoid: associative, with any grouping giving the same result up to rounding. The
maximum is carried along so that every exponent is at most 0, which is why neither large nor very negative scores
cause trouble.

#### Where it shows up
- **Fused softmax:** each thread reduces its slice to `(m, l)`, a warp shuffle reduction merges the 32 states, and a
  second pass writes `exp(x − m) / l`. One read of the row finds both the maximum and the sum.
- **Flash attention:** `a` is a row of `d` values and each key tile is a chunk. The factor `exp(m_old − m_new)` is
  the `alpha` that rescales the accumulator, and it is exactly 1 whenever the tile brought no new maximum.

#### Pitfalls
- Computing `exp(s)` and normalizing later: overflows near 89 in FP32.
- Scaling only `l` and forgetting `a`.
- Merging a state with itself or with an "empty" state that has `m = 0`: the identity is `m = −∞, l = 0, a = 0`.
