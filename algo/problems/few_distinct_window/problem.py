import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 20, "rust": 20}


def reference(experts, k):
    count, best, l = {}, 0, 0
    for r, e in enumerate(experts):
        count[e] = count.get(e, 0) + 1
        while len(count) > k:
            old = experts[l]
            count[old] -= 1
            if count[old] == 0:
                del count[old]
            l += 1
        best = max(best, r - l + 1)
    return best


def _case(seed, n, n_experts, k, name, drift=0.002):
    """Tokens drawn from a small working set of experts that drifts slowly, as in a real routing trace."""
    rng = random.Random(seed)
    pool = rng.sample(range(n_experts), min(n_experts, k + 1))
    out = []
    for _ in range(n):
        if rng.random() < drift:
            pool[rng.randrange(len(pool))] = rng.randrange(n_experts)
        out.append(rng.choice(pool))
    return {"_name": name, "experts": out, "k": k}


def functional_cases():
    return [
        {"_name": "example", "experts": [4, 1, 4, 4, 2, 2, 4, 7, 7, 1], "k": 2},
        {"_name": "no tokens", "experts": [], "k": 3},
        {"_name": "one expert", "experts": [5, 5, 5, 5], "k": 1},
        {"_name": "k covers all", "experts": [1, 2, 3, 1, 2], "k": 10},
        {"_name": "all different", "experts": [1, 2, 3, 4, 5], "k": 2},
        {"_name": "k = 1", "experts": [3, 3, 1, 1, 1, 3, 2, 2], "k": 1},
        _case(1, 40, 6, 2, "random n=40", drift=0.1),
        _case(2, 3000, 30, 4, "random n=3000", drift=0.01),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 300_000, 64, 6, "perf")


def build() -> Problem:
    return Problem(
        slug="few_distinct_window",
        title="Longest stretch with few distinct experts",
        difficulty="medium",
        summary="A sliding window with a counter: the longest run of routed tokens that touches at most k distinct experts.",
        params=["experts", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["sliding window", "hash map"],
    )
