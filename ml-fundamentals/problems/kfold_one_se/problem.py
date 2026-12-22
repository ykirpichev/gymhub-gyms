from collections import Counter

import numpy as np

from gymkit.spec import Problem


def reference(x, y, device, degrees, k):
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


def case(name, seed, devices, k, degrees, noise, curve, max_rows=9, effect=0.0):
    rng = np.random.default_rng(seed)
    device, x, y = [], [], []
    for d in range(devices):
        shift, offset = rng.uniform(-0.3, 0.3), rng.normal(0, effect) if effect else 0.0
        for _ in range(int(rng.integers(2, max_rows))):
            v = float(np.clip(rng.uniform(-0.7, 0.7) + shift, -1, 1))
            device.append(d * 7 % devices)
            x.append(round(v, 4))
            y.append(round(float(curve(v) + offset + rng.normal(0, noise)), 4))
    return {"_name": name, "x": x, "y": y, "device": device, "degrees": degrees, "k": k}


def cases():
    return [
        case("a cubic, degrees out of order", 1, 25, 5, [4, 1, 3, 2, 6], 0.1, lambda v: 2 * v**3 - v),
        case("noise: a simpler degree is within one standard error", 10, 25, 4, [1, 2, 3, 5, 7], 0.4, lambda v: v + 0.6 * v * v),
        case("devices differ from each other", 3, 31, 5, [1, 2, 3, 4], 0.05, lambda v: np.sin(3 * v), effect=0.5),
        case("unequal devices", 4, 23, 3, [0, 1, 2, 3], 0.2, lambda v: v * v, max_rows=40),
        case("many devices", 6, 149, 10, [9, 7, 5, 3, 1], 0.3, lambda v: np.sin(4 * v)),
    ]


def build():
    return Problem(slug="kfold_one_se", title="Choose a degree you can defend", difficulty="medium",
                   summary="Grouped k-fold cross-validation and the one-standard-error rule.",
                   params=["x", "y", "device", "degrees", "k"], reference=reference, functional_cases=cases)
