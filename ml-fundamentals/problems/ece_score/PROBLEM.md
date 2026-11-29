# Expected calibration error

Compute the expected calibration error of a binary classifier's confidences.

- `conf`: the confidence of each prediction (the probability of the predicted class), each in `[0, 1]`.
- `correct`: `1` if the prediction was right, `0` otherwise.
- `bins`: the number of equal-width bins on `[0, 1]`.

Example `i` goes in bin `min(floor(conf[i] · bins), bins − 1)` (so a confidence of exactly 1 is in the last bin).
`ECE = Σ_b (n_b / N) · |mean(correct in b) − mean(conf in b)|`, over non-empty bins. Return it as a float.
