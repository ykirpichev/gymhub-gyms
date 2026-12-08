import random
from collections import Counter

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 45, "rust": 45}


def reference(events, required):
    need = Counter(required)
    missing, best, l = len(required), -1, 0
    for r, tag in enumerate(events):
        if need[tag] > 0:
            missing -= 1
        need[tag] -= 1
        while missing == 0:
            if best == -1 or r - l + 1 < best:
                best = r - l + 1
            old = events[l]
            need[old] += 1
            if need[old] > 0:
                missing += 1
            l += 1
    return best


def _case(seed, n, n_tags, n_required, name):
    rng = random.Random(seed)
    tags = [f"t{i}" for i in range(n_tags)]
    weights = [1.0 / (i + 1) for i in range(n_tags)]
    events = rng.choices(tags, weights=weights, k=n)
    required = rng.choices(tags[: max(2, n_tags // 2)], k=n_required)
    return {"_name": name, "events": events, "required": required}


def functional_cases():
    return [
        {"_name": "example", "events": ["load", "eval", "ckpt", "load", "oom", "eval", "load", "ckpt"], "required": ["ckpt", "eval", "oom"]},
        {"_name": "one event", "events": ["oom"], "required": ["oom"]},
        {"_name": "never covered", "events": ["a", "b", "a"], "required": ["a", "c"]},
        {"_name": "repeats required", "events": ["r", "x", "r", "y", "x", "r", "r"], "required": ["r", "r", "x"]},
        {"_name": "not enough repeats", "events": ["r", "x", "y"], "required": ["r", "r"]},
        {"_name": "at the end", "events": ["a", "a", "a", "b", "c"], "required": ["c", "b"]},
        {"_name": "at the start", "events": ["c", "b", "a", "a", "a"], "required": ["b", "c"]},
        _case(1, 30, 5, 3, "random n=30"),
        _case(2, 3000, 12, 5, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 300_000, 40, 12, "perf")


def build() -> Problem:
    return Problem(
        slug="cover_all_tags",
        title="Shortest log window that covers every tag",
        difficulty="hard",
        summary="The minimum-window pattern: the shortest run of log events that contains every required tag, with repeats, in O(n).",
        params=["events", "required"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["sliding window", "hash map"],
    )
