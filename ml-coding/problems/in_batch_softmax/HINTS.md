## Hint 1

`S = q @ d.T / tau`; `S - np.asarray(logq)[None, :]` for the correction.

## Hint 2

The loss of row `i` is `logsumexp(S[i]) - S[i][i]`.
