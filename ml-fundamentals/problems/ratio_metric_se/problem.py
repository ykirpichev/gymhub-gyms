from collections import defaultdict
from math import sqrt

import numpy as np

from gymkit.spec import Problem


def reference(rows):
    users = {"A": defaultdict(lambda: [0, 0]), "B": defaultdict(lambda: [0, 0])}
    for user, arm, clicks, views in rows:
        users[arm][user][0] += clicks
        users[arm][user][1] += views

    def analyse(arm):
        pairs = [(c, v) for c, v in users[arm].values() if v]
        n = len(pairs)
        total_views = sum(v for _, v in pairs)
        ratio = sum(c for c, _ in pairs) / total_views
        squares = sum(((c - ratio * v) * n / total_views) ** 2 for c, v in pairs)
        return ratio, squares / (n - 1) / n

    a, var_a = analyse("A")
    b, var_b = analyse("B")
    se = sqrt(var_a + var_b)
    return [a, b, b - a, se, (b - a) / se]


def case(name, seed, users, lift, days, idle=0.1):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        arm = "AB"[int(rng.integers(2))]
        rate = min(0.95, rng.beta(1, 9) * (1 + lift * (arm == "B")))
        gone = rng.random() < idle
        for _ in range(int(rng.integers(1, days + 1))):
            views = 0 if gone else int(rng.geometric(0.2)) - 1
            rows.append([f"u{u}", arm, int(rng.binomial(views, rate)), views])
    return {"_name": name, "rows": [rows[i] for i in rng.permutation(len(rows))]}


def cases():
    return [
        {"_name": "two users per arm", "rows": [["a", "A", 1, 10], ["b", "A", 5, 20], ["c", "B", 3, 10], ["d", "B", 2, 30]]},
        {"_name": "several rows per user", "rows": [["a", "A", 1, 4], ["a", "A", 0, 6], ["b", "A", 5, 20], ["c", "B", 3, 10],
                                                    ["d", "B", 2, 10], ["d", "B", 0, 20]]},
        {"_name": "a user without views", "rows": [["a", "A", 1, 10], ["b", "A", 5, 20], ["x", "A", 0, 0], ["c", "B", 3, 10],
                                                   ["d", "B", 2, 30], ["y", "B", 0, 0]]},
        case("300 users over a week", 1, 300, 0.0, 7),
        case("5,000 users with a real lift", 2, 5000, 0.2, 14),
    ]


def build():
    return Problem(slug="ratio_metric_se", title="Test a click-through rate properly", difficulty="medium",
                   summary="Delta-method standard errors for a ratio metric randomized by user.", params=["rows"],
                   reference=reference, functional_cases=cases, atol=1e-9, rtol=1e-6)
