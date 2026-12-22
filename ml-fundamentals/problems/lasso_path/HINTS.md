## Hint 1

Center `X` and `y`; the intercept disappears.

## Hint 2

With residual `r = y − Xw`, the update for column `j` uses `rho = x_j·r/n + a_j·w_j` and `a_j = x_j·x_j/n`: `w_j = soft(rho, λ) / a_j`. Update `r` right after `w_j` changes.

## Hint 3

All weights are zero exactly when `λ ≥ max_j |x_j·y|/n`.

## Hint 4

Solve the largest `λ` first and start each fit from the previous one.
