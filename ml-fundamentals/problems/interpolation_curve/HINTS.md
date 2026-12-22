## Hint 1

`np.linalg.lstsq` returns the minimum-norm solution when there are many. `np.linalg.solve(F.T @ F, …)` fails there, because `FᵀF` is singular.

## Hint 2

Ridge without a singular matrix: append `sqrt(ridge)·I` below `F` and zeros below `y`, then use `lstsq`.

## Hint 3

Use the same `V[:, :k]` and the same scaling for training and test rows.
