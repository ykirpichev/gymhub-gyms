# Tune ridge with leave-one-out

A pricing job retunes a ridge regression every night on a few thousand rows. Pick `λ` by leave-one-out error, exactly, without refitting the model for every row.

For each `λ` in `lams`, ridge minimizes `Σ (yᵢ − w·xᵢ − b)² + λ‖w‖²`. The intercept `b` is **not** penalized. The leave-one-out error of `λ` is the mean over `i` of `(yᵢ − prediction for xᵢ of the model fitted on all other rows)²`.

Return `[best_lam, errors]`, with `errors` in the order of `lams` and the first `λ` on a tie. All `λ > 0`. `X` can have more columns than rows, and its columns may be linearly dependent. The large case has 3,000 rows and 60 values of `λ`; refitting each time doesn't finish.
