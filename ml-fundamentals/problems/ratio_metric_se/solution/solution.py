from collections import defaultdict
from math import sqrt


def solve(rows):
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
