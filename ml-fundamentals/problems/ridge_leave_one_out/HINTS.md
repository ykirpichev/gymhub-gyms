## Hint 1

Center `X` and `y` on all rows, then solve ridge without an intercept.

## Hint 2

Centering hides the intercept's own leverage. A model with only an intercept has `ŷᵢ = mean(y)`, so its leverage is `1/n` for every row.

## Hint 3

With `U, s, Vᵀ = svd(Xc)`: the shrinkage is `d = s² / (s² + λ)`, the fit is `U @ (d * (Uᵀ yc))` and the leverages are `(U² @ d) + 1/n`.
