One SVD costs `O(n d²)`; after it, each `λ` costs `O(n d)`. Refitting would cost a solve for every row and every `λ`, 180,000 of them in the large case.

The usual bug is a leverage without the `1/n`. Leaving a row out also changes the mean, and that term accounts for it. On the first case the error is visible in the second digit; with 3,000 rows it nearly disappears, which is how such a bug survives a test on large data.

This is what scikit-learn's `RidgeCV` does by default.
