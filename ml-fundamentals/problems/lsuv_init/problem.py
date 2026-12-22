import numpy as np

from gymkit.spec import Problem


def reference(X, weights):
    x = np.asarray(X, float)
    factors, sizes = [], []
    for W in weights:
        z = x @ np.asarray(W, float)
        std = float(z.std())
        factor = 1.0 if std < 1e-8 else 1.0 / std
        z = z * factor
        x = np.maximum(z, 0) + (x if z.shape == x.shape else 0)
        factors.append(factor)
        sizes.append(float(np.sqrt(np.mean(x ** 2))))
    return [factors, sizes]


def case(name, seed, rows, widths, scale, shift=0.0, dead=None):
    rng = np.random.default_rng(seed)
    weights = [(rng.normal(size=(a, b)) * scale).round(5) for a, b in zip(widths, widths[1:])]
    if dead is not None:
        weights[dead] *= 0
    return {"_name": name, "X": (rng.normal(size=(rows, widths[0])) + shift).round(4).tolist(),
            "weights": [w.tolist() for w in weights]}


def cases():
    return [
        {"_name": "one layer", "X": [[1.0, 2.0], [3.0, -1.0]], "weights": [[[2.0], [1.0]]]},
        case("weights far too small", 1, 16, [8, 16, 4], 0.01),
        case("residual layers", 2, 16, [6, 12, 12, 12, 3], 2.0),
        case("a layer of zeros", 3, 10, [5, 7, 7, 4], 1.0, dead=1),
        case("inputs that are not centered", 4, 32, [10, 20, 20, 20, 20, 20, 5], 0.3, shift=5.0),
    ]


def build():
    return Problem(slug="lsuv_init", title="Initialize from data", difficulty="medium",
                   summary="Rescale each layer so a real batch keeps its scale.", params=["X", "weights"],
                   reference=reference, functional_cases=cases, atol=1e-7, rtol=1e-6)
