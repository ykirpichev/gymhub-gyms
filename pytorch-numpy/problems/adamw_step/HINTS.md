## Hint 1

Update `m` and `v` first, then bias-correct copies of them; keep the uncorrected `m` and `v` for the return value.

## Hint 2

Apply the weight decay to the old parameter value, before the Adam update.
