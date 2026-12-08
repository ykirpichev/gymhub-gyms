import bisect
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 30, "rust": 30}


def reference(losses):
    n = len(losses)
    # longest[i]: the longest strictly decreasing chain that starts at checkpoint i.
    # Read right to left, such a chain is strictly increasing, so this is patience sorting on the reversed list.
    longest = [0] * n
    tails = []
    for i in range(n - 1, -1, -1):
        pos = bisect.bisect_left(tails, losses[i])
        if pos == len(tails):
            tails.append(losses[i])
        else:
            tails[pos] = losses[i]
        longest[i] = pos + 1
    need = len(tails)
    chain, bound, i = [], float("inf"), 0
    while need:
        while longest[i] < need or losses[i] >= bound:
            i += 1
        chain.append(i)
        bound = losses[i]
        need -= 1
        i += 1
    return chain


def _random_case(seed, n, name, drift=0.0):
    rng = random.Random(seed)
    losses, value = [], 4.0
    for _ in range(n):
        value -= drift
        losses.append(round(value + rng.random(), 3))
    return {"_name": name, "losses": losses}


def functional_cases():
    return [
        {"_name": "example", "losses": [2.9, 2.4, 2.6, 2.1, 2.3, 1.8, 1.9, 1.7]},
        {"_name": "no checkpoints", "losses": []},
        {"_name": "one checkpoint", "losses": [3.5]},
        {"_name": "equal losses do not chain", "losses": [2.0, 2.0, 2.0]},
        {"_name": "loss only goes up", "losses": [1.0, 1.5, 2.0, 2.5]},
        {"_name": "loss only goes down", "losses": [4.0, 3.0, 2.0, 1.0]},
        {"_name": "earliest indices win a tie", "losses": [5, 6, 4, 3, 3.5, 1]},
        {"_name": "integers with spikes", "losses": [10, 30, 9, 31, 8, 32, 7]},
        _random_case(1, 50, "random noisy n=50", drift=0.05),
        _random_case(2, 3000, "random noisy n=3000", drift=0.001),
        _random_case(3, 2000, "random flat n=2000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 200_000, "perf", drift=0.00002)


def build() -> Problem:
    return Problem(
        slug="checkpoint_chain",
        title="Longest chain of improving checkpoints",
        difficulty="hard",
        summary="Patience sorting from the right gives the longest improving chain from each checkpoint; a greedy pass picks the earliest one.",
        params=["losses"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["dynamic programming", "binary search", "patience sorting"],
    )
