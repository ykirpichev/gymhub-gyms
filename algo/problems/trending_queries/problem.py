import heapq
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 900, "cpp": 60, "rust": 60}


def reference(log, now, window, k):
    count, last = {}, {}
    for t, query in log:
        if now - window < t <= now:
            count[query] = count.get(query, 0) + 1
            last[query] = max(last.get(query, t), t)
    return heapq.nsmallest(k, count, key=lambda q: (-count[q], -last[q], q))


WORDS = ["gpu", "cuda", "triton", "jax", "flash attention", "kv cache", "lora", "moe", "rope", "fp8",
         "nccl", "vllm", "pytorch", "llama", "bert", "adam", "softmax", "matmul", "quantization", "rag"]


def _random_case(seed, n, vocab, span, window, k, name):
    rng = random.Random(seed)
    words = [f"{rng.choice(WORDS)} {i}" if i >= len(WORDS) else WORDS[i] for i in range(vocab)]
    weights = [1 / (i + 1) for i in range(vocab)]
    picks = rng.choices(words, weights=weights, k=n)
    log = [[rng.randint(0, span), q] for q in picks]
    return {"_name": name, "log": log, "now": span - span // 10, "window": window, "k": k}


def functional_cases():
    return [
        {
            "_name": "example",
            "log": [[1, "lora"], [3, "rope"], [5, "lora"], [6, "rope"], [8, "moe"], [9, "rope"], [9, "lora"], [12, "moe"]],
            "now": 10, "window": 6, "k": 2,
        },
        {"_name": "empty log", "log": [], "now": 5, "window": 5, "k": 3},
        {"_name": "nothing in the window", "log": [[1, "a"], [2, "b"]], "now": 100, "window": 10, "k": 2},
        {"_name": "k larger than the distinct queries", "log": [[4, "b"], [5, "a"]], "now": 5, "window": 5, "k": 10},
        {"_name": "window edges: (now - window, now]", "log": [[0, "old"], [10, "edge"], [10, "edge"], [11, "in"], [20, "now"], [21, "future"]], "now": 20, "window": 10, "k": 5},
        {"_name": "tie on count and time: string order", "log": [[7, "beta"], [7, "alpha"], [3, "gamma"]], "now": 7, "window": 7, "k": 3},
        {"_name": "unsorted log", "log": [[9, "x"], [2, "y"], [8, "y"], [1, "x"], [5, "z"], [6, "z"]], "now": 9, "window": 9, "k": 3},
        {"_name": "case matters", "log": [[1, "GPU"], [1, "gpu"], [2, "gpu"]], "now": 2, "window": 5, "k": 2},
        _random_case(1, 200, 30, 100, 40, 5, "random n=200"),
        _random_case(2, 5000, 400, 10000, 2500, 10, "random n=5000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 300_000, 50_000, 10_000_000, 4_000_000, 20, "perf")


def build() -> Problem:
    return Problem(
        slug="trending_queries",
        title="Trending queries",
        difficulty="medium",
        summary="Count queries inside a time window with a hash map, then pick the top k with a heap and a three-part ranking key.",
        params=["log", "now", "window", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["hash map", "heap", "sorting"],
    )
