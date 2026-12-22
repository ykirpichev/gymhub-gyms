## Hint 1

Start from ordinary least squares. Then repeat: residuals, weights `min(1, δ/|r|)`, weighted least squares.

## Hint 2

Weighted least squares is ordinary least squares after multiplying each row of `X` and `y` by `sqrt(weight)`.

## Hint 3

`δ / np.maximum(np.abs(r), δ)` equals the weight and never divides by zero.
