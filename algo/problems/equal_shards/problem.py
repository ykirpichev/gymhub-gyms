import random
from functools import lru_cache

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 3000, "cpp": 45, "rust": 45}


def reference(sizes, k):
    total = sum(sizes)
    if total % k:
        return False
    target = total // k
    if max(sizes) > target:
        return False
    n = len(sizes)
    full = (1 << n) - 1
    sums = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = mask & -mask
        sums[mask] = sums[mask ^ low] + sizes[low.bit_length() - 1]

    @lru_cache(maxsize=None)
    def can(mask):
        if mask == full:
            return True
        fill = sums[mask] % target
        for i in range(n):
            if not mask & (1 << i) and fill + sizes[i] <= target:
                if can(mask | (1 << i)):
                    return True
        return False

    return can(0)


def _hard_no(seed, n, k, name):
    """Divisible total, every size below the target, and (usually) no equal split."""
    rng = random.Random(seed)
    while True:
        sizes = [rng.randint(20, 60) * 2 for _ in range(n)]
        sizes[-1] += (-sum(sizes)) % k
        if sum(sizes) % k == 0 and max(sizes) <= sum(sizes) // k:
            return {"_name": name, "sizes": sizes, "k": k}


def _yes(seed, n, k, name):
    rng = random.Random(seed)
    target = rng.randint(30, 60)
    sizes = []
    per = n // k
    for d in range(k):
        parts = per if d < k - 1 else n - per * (k - 1)
        cuts = sorted(rng.sample(range(1, target), parts - 1)) if parts > 1 else []
        prev = 0
        for c in cuts + [target]:
            sizes.append(c - prev)
            prev = c
    rng.shuffle(sizes)
    return {"_name": name, "sizes": sizes, "k": k}


def functional_cases():
    return [
        {"_name": "example: yes", "sizes": [4, 3, 2, 3, 5, 2, 1], "k": 4},
        {"_name": "example: total not divisible", "sizes": [2, 2, 2, 2, 3, 3], "k": 3},
        {"_name": "k = 1", "sizes": [5, 7, 1], "k": 1},
        {"_name": "k = n, all equal", "sizes": [3, 3, 3, 3], "k": 4},
        {"_name": "k = n, not equal", "sizes": [3, 3, 3, 5], "k": 2 + 2},
        {"_name": "one layer too big", "sizes": [9, 1, 1, 1], "k": 2},
        {"_name": "divisible but impossible", "sizes": [3, 3, 2, 2, 2], "k": 2},
        {"_name": "greedy fails, search succeeds", "sizes": [7, 6, 5, 4, 3, 2, 1, 4], "k": 4},
        _yes(1, 10, 3, "random yes n=10"),
        _hard_no(2, 12, 3, "random n=12"),
        _yes(3, 14, 4, "random yes n=14"),
    ]


def performance_case(seed: int = 0):
    return _hard_no(seed, 18, 3 + seed % 2, "perf")


def build() -> Problem:
    return Problem(
        slug="equal_shards",
        title="Split layers into equal shards",
        difficulty="medium",
        summary="Can n layers be split into k groups of equal total size? Backtracking over which layers are used, memoized by bitmask.",
        params=["sizes", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["backtracking", "bitmask"],
    )
