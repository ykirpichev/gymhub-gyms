from collections import Counter

import numpy as np


def solve(x, y, device, degrees, k):
    x, y = np.asarray(x, float), np.asarray(y, float)
    load = [0] * k
    fold_of = {}
    for d, rows in sorted(Counter(device).items(), key=lambda item: (-item[1], item[0])):
        fold = min(range(k), key=lambda f: (load[f], f))
        fold_of[d] = fold
        load[fold] += rows
    folds = np.array([fold_of[d] for d in device])

    scores, errors = [], []
    for degree in degrees:
        features = np.vander(x, degree + 1)
        mse = []
        for f in range(k):
            held = folds == f
            coef = np.linalg.lstsq(features[~held], y[~held], rcond=None)[0]
            mse.append(np.mean((features[held] @ coef - y[held]) ** 2))
        scores.append(float(np.mean(mse)))
        errors.append(float(np.std(mse, ddof=1) / np.sqrt(k)))
    i = int(np.argmin(scores))
    limit = scores[i] + errors[i]
    chosen = min(d for d, s in zip(degrees, scores) if s <= limit)
    return [degrees[i], chosen, scores, errors[i]]
