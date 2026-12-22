import numpy as np

from gymkit.spec import Problem


def reference(grads, per_worker):
    G = np.asarray(grads, float)
    trace = float(G.var(axis=0, ddof=1).sum() * per_worker)
    mean = G.mean(axis=0)
    signal = float(mean @ mean) - trace / (len(G) * per_worker)
    return [trace, signal, trace / signal if signal > 0 else None]


def case(name, seed, workers, params, per_worker, length, noise):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=params)
    g *= length / np.linalg.norm(g)
    grads = g + rng.normal(0, noise / np.sqrt(per_worker), (workers, params))
    return {"_name": name, "grads": grads.round(6).tolist(), "per_worker": per_worker}


def cases():
    return [
        {"_name": "two workers, two parameters", "grads": [[3.0, 1.0], [1.0, 1.0]], "per_worker": 4},
        {"_name": "workers agree", "grads": [[0.5, -0.5], [0.5, -0.5], [0.5, -0.5]], "per_worker": 8},
        {"_name": "the noise hides the gradient", "grads": [[1.0, -1.0], [-1.0, 1.0]], "per_worker": 1},
        case("eight workers", 1, 8, 200, 32, 1.0, 0.5),
        case("a noisy language model", 2, 16, 2000, 4, 0.8, 0.3),
    ]


def build():
    return Problem(slug="gradient_noise_scale", title="Estimate the useful batch size", difficulty="medium",
                   summary="The gradient noise scale from per-worker gradients.", params=["grads", "per_worker"],
                   reference=reference, functional_cases=cases, atol=1e-7, rtol=1e-6)
