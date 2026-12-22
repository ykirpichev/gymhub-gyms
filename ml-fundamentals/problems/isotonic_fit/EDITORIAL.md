Every point is pushed once and merged at most once, so after sorting the fit is `O(n)`. Repeatedly scanning the whole list for the next violation is quadratic on a score that ranks backwards.

Ties have to be merged first. Otherwise the answer depends on the order in which equal scores happen to arrive.

If the calibrated curve is flat over most of its range, the score carries no information there. When it is flat everywhere, the model ranks no better than chance, and calibration can't add what isn't there.
