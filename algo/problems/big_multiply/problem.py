import random
import sys

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 5000, "cpp": 5, "rust": 5}


def reference(a, b):
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    return str(int(a) * int(b))


def _number(rng, digits):
    if digits == 1:
        return str(rng.randint(0, 9))
    return str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(digits - 1))


def _random_case(seed, da, db, name):
    rng = random.Random(seed)
    return {"_name": name, "a": _number(rng, da), "b": _number(rng, db)}


def functional_cases():
    return [
        {"_name": "example", "a": "1234", "b": "5678"},
        {"_name": "zero", "a": "0", "b": "98765432109876543210"},
        {"_name": "one", "a": "1", "b": "100000000000000000000000000000000000001"},
        {"_name": "single digits", "a": "7", "b": "8"},
        {"_name": "all nines", "a": "9" * 300, "b": "9" * 300},
        {"_name": "powers of ten", "a": "1" + "0" * 250, "b": "1" + "0" * 333},
        _random_case(1, 37, 5, "unequal lengths"),
        _random_case(2, 200, 199, "random 200 digits"),
        _random_case(3, 4000, 3500, "random 4,000 digits"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 12000, 12000, "perf")


def build() -> Problem:
    return Problem(
        slug="big_multiply",
        title="Multiply numbers too big for a register",
        difficulty="hard",
        summary="Karatsuba multiplication: three half-size products instead of four, O(n^1.585) instead of O(n^2).",
        params=["a", "b"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["divide and conquer", "karatsuba", "big integers", "master method"],
    )
