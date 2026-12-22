import signal

import numpy as np

from gymkit.spec import Problem


def reference(scores, fraud, amounts, review_cost, catch_rate, capacity):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    cost = sum(a for a, f in zip(amounts, fraud) if f)
    best = [None, cost, 0]
    for count, i in enumerate(order[:capacity], start=1):
        cost += review_cost - (catch_rate * amounts[i] if fraud[i] else 0)
        tied = count < len(order) and scores[order[count]] == scores[i]
        if not tied and cost < best[1] - 1e-9:
            best = [scores[i], cost, count]
    return best


def _limited(fn, seconds=10):
    """Fail a case that runs far longer than the intended algorithm needs."""
    def stop(*_):
        raise TimeoutError(f"still running after {seconds} s: look for a better algorithm")
    try:
        old = signal.signal(signal.SIGALRM, stop)
    except (ValueError, AttributeError):  # not the main thread, or no SIGALRM
        return fn()
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def case(name, seed, n, review_cost, catch_rate, capacity, digits=2, rate=0.05):
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < rate
    scores = np.clip(np.where(fraud, rng.beta(5, 2, n), rng.beta(2, 6, n)), 0, 1).round(digits)
    amounts = np.exp(rng.normal(4, 1, n)).round(2)
    return {"_name": name, "scores": scores.tolist(), "fraud": fraud.astype(int).tolist(), "amounts": amounts.tolist(),
            "review_cost": review_cost, "catch_rate": catch_rate, "capacity": capacity}


def cases():
    return [
        {"_name": "five transactions", "scores": [0.9, 0.7, 0.6, 0.4, 0.2], "fraud": [1, 0, 1, 0, 0],
         "amounts": [80.0, 20.0, 50.0, 35.0, 10.0], "review_cost": 10.0, "catch_rate": 1.0, "capacity": 5},
        {"_name": "the best cut would split a tie", "scores": [0.9, 0.8, 0.8, 0.8], "fraud": [0, 1, 0, 0],
         "amounts": [10.0, 25.0, 10.0, 10.0], "review_cost": 9.0, "catch_rate": 1.0, "capacity": 4},
        {"_name": "a tied block does not fit the capacity", "scores": [0.9, 0.5, 0.5, 0.5], "fraud": [1, 1, 1, 1],
         "amounts": [40.0, 90.0, 90.0, 90.0], "review_cost": 5.0, "catch_rate": 0.9, "capacity": 3},
        {"_name": "no fraud", "scores": [0.3, 0.2], "fraud": [0, 0], "amounts": [5.0, 5.0],
         "review_cost": 1.0, "catch_rate": 1.0, "capacity": 2},
        {"_name": "no reviewers", "scores": [0.9, 0.2], "fraud": [1, 0], "amounts": [50.0, 5.0],
         "review_cost": 1.0, "catch_rate": 1.0, "capacity": 0},
        case("2,000 transactions with many ties", 2, 2000, 12.0, 0.8, 300),
        case("200,000 transactions", 3, 200_000, 25.0, 0.7, 30_000, digits=4, rate=0.01),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="alert_threshold", title="Staff a fraud queue", difficulty="medium",
                   summary="Choose the cheapest review threshold with ties and a capacity.",
                   params=["scores", "fraud", "amounts", "review_cost", "catch_rate", "capacity"],
                   reference=reference, functional_cases=cases, call=call)
