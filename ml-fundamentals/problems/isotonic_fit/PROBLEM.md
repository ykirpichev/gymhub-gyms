# Calibrate a boosted model

Fit isotonic calibration on validation rows and apply it to live scores.

1. Merge validation rows with equal scores into one point: its value is their mean label, its weight their number.
2. Find the non-decreasing values, one per distinct score, that minimize the weighted squared distance to those points.
3. Calibrate each value in `live`: interpolate linearly between the neighbouring distinct scores. Below the lowest or above the highest score, use the value at that end.

Return the calibrated values for `live`. There can be 200,000 validation rows, and merging one block at a time by rescanning the list is too slow.
