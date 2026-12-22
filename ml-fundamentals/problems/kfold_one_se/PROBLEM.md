# Choose a degree you can defend

Predict a sensor reading `y` from `x` with a polynomial. Several rows come from the same device, and the model will be used on new devices.

1. **Assign devices to folds.** Take the devices from most rows to fewest (ties: the smaller device id first) and put each one in the fold that has the fewest rows so far (ties: the lower fold number).
2. For each degree, fit least squares on the rows outside a fold and compute the mean squared error on the fold. The score of a degree is the mean of its `k` fold errors, and its standard error is `std(fold errors, ddof=1) / sqrt(k)`.
3. `best` is the degree with the lowest score. `chosen` is the **smallest** degree whose score is at most `score(best) + standard_error(best)`.

Return `[best, chosen, scores, se]` with `scores` in the order of `degrees` and `se` the standard error of `best`. `degrees` is not sorted. Every fold receives at least one device, and every fit has more rows than coefficients.
