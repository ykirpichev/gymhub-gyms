# Speculative decoding: accept or resample

Implement the verification step of speculative decoding, with the random numbers given so the result is
deterministic.

- `draft`: the `k` tokens the draft model proposed.
- `p`: `k` distributions (lists of `V` probabilities); `p[i]` is the draft's distribution for position `i`.
- `q`: `k + 1` distributions from the target; `q[i]` for position `i`, and `q[k]` for the token after all `k`.
- `u`: `k` uniform numbers in `[0, 1)`; `r`: one more.

For `i = 0 .. k-1`, with `x = draft[i]`: if `u[i] < q[i][x] / p[i][x]`, accept `x` and continue. Otherwise sample a
replacement from the residual `max(0, q[i] - p[i])` (elementwise) normalized to sum 1, append it, and stop. If all `k`
are accepted, sample one token from `q[k]` and append it.

To **sample** with `r` from a distribution `f`: return the smallest index `j` with `f[0] + … + f[j] > r`.

Return the list of tokens produced (between 1 and `k + 1` of them).
