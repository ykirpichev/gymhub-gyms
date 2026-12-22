import numpy as np

from gymkit.spec import Problem


def reference(probs, source):
    P, source = np.asarray(probs, float), np.asarray(source, float)

    def correct(mix):
        ratio = np.divide(mix, source, out=np.zeros_like(source), where=source > 0)
        q = P * ratio
        return q / q.sum(axis=1, keepdims=True)

    mix = source.copy()
    for _ in range(100_000):
        new = correct(mix).mean(axis=0)
        done = np.max(np.abs(new - mix)) <= 1e-12
        mix = new
        if done:
            break
    changed = int(np.sum(correct(mix).argmax(axis=1) != P.argmax(axis=1)))
    return [mix.tolist(), changed]


def case(name, seed, n, source, target, spread, empty=False):
    rng = np.random.default_rng(seed)
    source, target = np.asarray(source, float), np.asarray(target, float)
    k = len(source)
    centers = rng.normal(size=(k, 3)) * spread
    y = rng.choice(k, n, p=target)
    x = centers[y] + rng.normal(size=(n, 3))
    like = np.exp(-0.5 * ((x[:, None] - centers[None]) ** 2).sum(axis=2))
    p = like * source
    p /= p.sum(axis=1, keepdims=True)
    return {"_name": name, "probs": p.round(6).tolist(), "source": source.tolist()}


def cases():
    return [
        {"_name": "four patients", "probs": [[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]], "source": [0.5, 0.5]},
        case("flu season: 10% became 60%", 1, 400, [0.9, 0.1], [0.4, 0.6], 1.2),
        case("three classes", 2, 600, [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], 1.5),
        case("nothing changed", 3, 500, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2], 1.5),
        case("a class the model never saw", 4, 300, [0.7, 0.3, 0.0], [0.3, 0.7, 0.0], 1.5),
        case("5,000 rows, six classes", 5, 5000, [0.4, 0.2, 0.15, 0.1, 0.1, 0.05], [0.05, 0.1, 0.1, 0.15, 0.2, 0.4], 1.5),
    ]


def build():
    return Problem(slug="label_shift_em", title="Estimate this month's class mix", difficulty="hard",
                   summary="EM for label shift from unlabeled predictions.", params=["probs", "source"],
                   reference=reference, functional_cases=cases, atol=1e-4, rtol=1e-4)
