## Hint 1

Build the `B × B` matrix with one matrix product, `U @ V.T`.

## Hint 2

`logsumexp(x) = m + ln Σ exp(x − m)` with `m = max(x)`, row by row.
