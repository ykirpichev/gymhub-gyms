import heapq
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 120, "rust": 120}


def reference(sizes):
    heap = list(sizes)
    heapq.heapify(heap)
    cost = 0
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        cost += a + b
        heapq.heappush(heap, a + b)
    return cost


def _case(seed, n, high, name):
    rng = random.Random(seed)
    return {"_name": name, "sizes": [rng.randint(1, high) for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "sizes": [4, 8, 6, 12]},
        {"_name": "one file", "sizes": [100]},
        {"_name": "two files", "sizes": [3, 9]},
        {"_name": "equal sizes", "sizes": [5, 5, 5, 5]},
        {"_name": "one huge file", "sizes": [1000, 1, 1, 1, 1]},
        {"_name": "already sorted", "sizes": [1, 2, 3, 4, 5, 6]},
        _case(1, 15, 50, "random n=15"),
        _case(2, 3000, 10**6, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="merge_cost",
        title="Cheapest way to merge checkpoint shards",
        difficulty="medium",
        summary="Huffman's greedy: always merge the two smallest shards; a min-heap gives the cheapest total cost of merging everything into one file.",
        params=["sizes"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["greedy", "heap"],
    )
