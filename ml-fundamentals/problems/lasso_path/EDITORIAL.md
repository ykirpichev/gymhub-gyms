Keeping the residual up to date makes one coordinate cost `O(n)`; recomputing `X @ w` each time costs `O(nd)`. A warm start from the next larger `λ` usually needs only a few sweeps, because few weights change between neighbouring penalties.

Check any answer with the optimality conditions: `x_j·r/n = λ·sign(w_j)` for each nonzero weight, and `|x_j·r/n| ≤ λ` for each zero.

Because the penalty treats all weights alike, a feature measured in cents is penalized 100 times less than the same feature in dollars. Production pipelines standardize first, on training rows.
