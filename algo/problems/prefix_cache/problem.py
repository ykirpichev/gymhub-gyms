import random
from collections import OrderedDict

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 600, "cpp": 350, "rust": 350}


class _ReferenceCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.entries = OrderedDict()  # key -> tokens, least recently used first

    def get(self, key):
        if key not in self.entries:
            return -1
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key, tokens):
        if key in self.entries:
            self.used -= self.entries.pop(key)
        if tokens > self.capacity:
            return []
        evicted = []
        while self.used + tokens > self.capacity:
            old, size = self.entries.popitem(last=False)
            self.used -= size
            evicted.append(old)
        self.entries[key] = tokens
        self.used += tokens
        return evicted


def _drive(cls, capacity, ops):
    cache = cls(capacity)
    results = []
    for op in ops:
        if op[0] == "get":
            results.append(cache.get(op[1]))
        elif op[0] == "put":
            results.append(cache.put(op[1], op[2]))
        else:
            raise ValueError(f"unknown op {op[0]!r}")
    return results


def reference(capacity, ops):
    return _drive(_ReferenceCache, capacity, ops)


def call(module, args):
    if not hasattr(module, "PrefixCache"):
        raise AttributeError("the solution does not define class PrefixCache")
    return _drive(module.PrefixCache, *args)


def compare(got, want, case):
    if not isinstance(got, list) or len(got) != len(want):
        raise AssertionError(f"expected {len(want)} results, one per op, got {got!r:.120}")
    for index, (g, w) in enumerate(zip(got, want)):
        if isinstance(w, list):
            g = list(g) if isinstance(g, (list, tuple)) else g
        if g != w:
            raise AssertionError(f"ops[{index}] = {case['ops'][index]!r} returned {g!r:.80}, expected {w!r:.80}")


def _random_case(seed, capacity, n_ops, key_space, max_tokens, get_ratio, name):
    rng = random.Random(seed)
    ops = []
    for _ in range(n_ops):
        key = f"p{rng.randrange(key_space)}"
        if rng.random() < get_ratio:
            ops.append(["get", key])
        else:
            ops.append(["put", key, rng.randint(1, max_tokens)])
    return {"_name": name, "capacity": capacity, "ops": ops}


def functional_cases():
    return [
        {
            "_name": "example",
            "capacity": 10,
            "ops": [["put", "sys", 4], ["put", "faq", 3], ["get", "sys"], ["put", "doc", 5],
                    ["get", "faq"], ["put", "huge", 11], ["put", "sys", 9], ["get", "doc"]],
        },
        {"_name": "no ops", "capacity": 5, "ops": []},
        {"_name": "get on empty cache", "capacity": 5, "ops": [["get", "a"], ["get", "b"]]},
        {"_name": "exactly full fits", "capacity": 6, "ops": [["put", "a", 2], ["put", "b", 4], ["get", "a"], ["get", "b"]]},
        {"_name": "one put evicts several", "capacity": 6, "ops": [["put", "a", 2], ["put", "b", 2], ["put", "c", 2], ["put", "d", 5], ["get", "a"], ["get", "c"], ["get", "d"]]},
        {"_name": "too big is never stored and drops the old entry", "capacity": 4, "ops": [["put", "a", 3], ["put", "a", 9], ["get", "a"], ["put", "b", 4]]},
        {"_name": "resize an entry in place", "capacity": 8, "ops": [["put", "a", 2], ["put", "b", 3], ["put", "a", 6], ["get", "b"], ["get", "a"]]},
        {"_name": "get refreshes recency", "capacity": 3, "ops": [["put", "a", 1], ["put", "b", 1], ["put", "c", 1], ["get", "a"], ["put", "d", 1], ["get", "b"], ["get", "a"]]},
        {"_name": "zero-token entry", "capacity": 2, "ops": [["put", "z", 0], ["put", "a", 2], ["get", "z"], ["put", "b", 1], ["get", "z"]]},
        _random_case(1, 20, 300, 15, 8, 0.5, "random capacity=20"),
        _random_case(2, 1000, 5000, 400, 60, 0.6, "random capacity=1000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 500_000, 300_000, 100_000, 64, 0.5, "perf")


def build() -> Problem:
    return Problem(
        slug="prefix_cache",
        title="Prompt prefix cache with a token budget",
        difficulty="medium",
        summary="A least-recently-used cache whose entries have sizes: O(1) get and put that evict until the new entry fits.",
        params=["capacity", "ops"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        compare=compare,
        call=call,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["class design", "hash map", "linked list"],
    )
