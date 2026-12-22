import numpy as np

from gymkit.spec import Problem


def reference(before, after, arm):
    known = [v for v in before if v is not None]
    fill = sum(known) / len(known) if known else 0.0
    x = np.array([fill if v is None else v for v in before], float)
    y, arm = np.asarray(after, float), np.asarray(arm)

    dx, dy = x.copy(), y.copy()
    for a in (0, 1):
        dx[arm == a] -= x[arm == a].mean()
        dy[arm == a] -= y[arm == a].mean()
    spread = float(dx @ dx)
    theta = float(dx @ dy) / spread if spread > 1e-12 else 0.0

    def effect(v):
        v0, v1 = v[arm == 0], v[arm == 1]
        se = np.sqrt(v0.var(ddof=1) / len(v0) + v1.var(ddof=1) / len(v1))
        return [float(v1.mean() - v0.mean()), float(se)]

    return [*effect(y), *effect(y - theta * (x - x.mean())), theta]


def case(name, seed, n, effect, new, link=0.8, split=0.5):
    rng = np.random.default_rng(seed)
    x = rng.gamma(2, 50, n)
    arm = (rng.random(n) < split).astype(int)
    arm[:4] = [0, 1, 0, 1]
    y = link * x + rng.normal(20, 30, n) + effect * arm
    gone = rng.random(n) < new
    return {"_name": name, "before": [None if g else round(float(v), 2) for v, g in zip(x, gone)],
            "after": y.round(2).tolist(), "arm": arm.tolist()}


def cases():
    return [
        {"_name": "six users", "before": [10.0, 20.0, 30.0, 10.0, 20.0, 30.0], "after": [11.0, 19.0, 33.0, 16.0, 24.0, 35.0],
         "arm": [0, 0, 0, 1, 1, 1]},
        {"_name": "only new users", "before": [None] * 4, "after": [1.0, 2.0, 4.0, 5.0], "arm": [0, 0, 1, 1]},
        {"_name": "a large effect must not change theta", "before": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
         "after": [1.0, 2.0, 3.0, 104.0, 105.0, 106.0], "arm": [0, 0, 0, 1, 1, 1]},
        case("1,000 users, a fifth of them new", 1, 1000, 5.0, 0.2),
        case("10% in treatment", 2, 3000, 4.0, 0.1, split=0.1),
        case("the past predicts nothing", 3, 500, 5.0, 0.0, link=0.0),
    ]


def build():
    return Problem(slug="cuped_estimate", title="Get more out of the same users", difficulty="medium",
                   summary="CUPED with new users and a within-arm theta.", params=["before", "after", "arm"],
                   reference=reference, functional_cases=cases, atol=1e-7, rtol=1e-6)
