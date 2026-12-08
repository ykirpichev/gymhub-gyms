import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 25, "rust": 25}
MOD = 998244353


def reference(a, b):
    # Kronecker substitution: pack each list into one big integer with 64-bit slots, multiply, unpack
    bits = 64
    pack = lambda xs: int.from_bytes(b"".join(x.to_bytes(8, "little") for x in xs), "little")
    product = pack(a) * pack(b)
    need = len(a) + len(b) - 1
    raw = product.to_bytes(8 * need + 8, "little")
    return [int.from_bytes(raw[8 * k:8 * k + 8], "little") % MOD for k in range(need)]


def _random(seed, n, m, top, name):
    rng = random.Random(seed)
    return {"_name": name, "a": [rng.randint(0, top) for _ in range(n)], "b": [rng.randint(0, top) for _ in range(m)]}


def functional_cases():
    return [
        {"_name": "example", "a": [1, 2, 3], "b": [4, 5]},
        {"_name": "single entries", "a": [7], "b": [6]},
        {"_name": "zeros", "a": [0, 0, 0], "b": [0, 5]},
        {"_name": "power of two lengths", "a": [1, 1, 1, 1], "b": [1, 2, 3, 4]},
        {"_name": "very different lengths", "a": [3], "b": list(range(1, 200))},
        {"_name": "past the modulus", "a": [10**6] * 3000, "b": [10**6] * 2000},
        _random(1, 17, 5, 9, "random small"),
        _random(2, 4000, 3000, 10**6, "random n=4000"),
    ]


def performance_case(seed: int = 0):
    return _random(seed, 32768, 32768, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="latency_convolution",
        title="The latency histogram of a two-stage pipeline",
        difficulty="hard",
        summary="Convolution with the number-theoretic transform (FFT modulo a prime): O(n log n) instead of O(n^2).",
        params=["a", "b"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["fft", "ntt", "convolution", "divide and conquer", "number theory"],
    )
