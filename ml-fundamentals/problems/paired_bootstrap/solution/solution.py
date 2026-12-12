import math


def solve(a, b, resamples, alpha):
    obs = sum(a) / len(a) - sum(b) / len(b)
    diffs = sorted(sum(a[i] - b[i] for i in idx) / len(idx) for idx in resamples)
    r = len(diffs)
    lo = diffs[int(math.floor(alpha / 2 * r))]
    hi = diffs[int(math.ceil((1 - alpha / 2) * r)) - 1]
    return [obs, lo, hi]
