## Hint 1

`(x * x).sum(1)` is a length-N vector; make it a column with `[:, None]` and the other norm a row with `[None, :]`.

## Hint 2

The cross term for every pair at once is one matrix product, `x @ y.T`.
