# Write the decision report

Put the course together. You get raw scores on a validation and a test set, and return what goes on the slide.

1. **Calibrate.** Fit `p = sigmoid(a·s + b)` on the validation rows by minimizing the summed log loss plus `0.5·1e-3·a²` (`b` isn't penalized).
2. **Decide.** Flag a test row if `p ≥ cost_fp / (cost_fp + cost_fn)`.
3. **Compare.** The cost of a row is `cost_fp` if a negative is flagged, `cost_fn` if a positive isn't, otherwise 0. The baseline is a constant policy: flag all or flag none, whichever is cheaper **on the validation rows** (a tie: flag none).
4. **Report the uncertainty.** A row's saving is its baseline cost minus its model cost. For each list of test indices in `resamples`, compute the mean saving. Sort the `R` means; the interval is `[means[floor(0.025·R)], means[ceil(0.975·R) − 1]]`.

Return a dict:

- `a`, `b`: the calibration, within 0.001
- `flagged`: the number of test rows flagged
- `baseline`: `"all"` or `"none"`
- `saving`: the mean saving per test row
- `interval`: `[low, high]`
- `ship`: `True` if `low > 0`

Scores can be large (hundreds), and both classes appear in the validation set.
