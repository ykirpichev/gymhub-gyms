## Hint 1

Compute the fold of every row once, before the loop over degrees: all degrees must see the same folds.

## Hint 2

`np.vander(x, degree + 1)` builds the design matrix and `np.linalg.lstsq` solves it.

## Hint 3

Average the `k` fold errors. Pooling all squared errors weights large folds more and gives another number.
