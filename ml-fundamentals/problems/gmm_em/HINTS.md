## Hint 1

`log N(x; μ, v) = −½ Σ_j [log(2π v_j) + (x_j − μ_j)²/v_j]`. Add `log(weight)` and keep everything in logs until the responsibilities.

## Hint 2

`X[:, None, :] - means[None]` has shape `(n, K, d)`.

## Hint 3

The variance uses the mean you just computed, not the old one.
