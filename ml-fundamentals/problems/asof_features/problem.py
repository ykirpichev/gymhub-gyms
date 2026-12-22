import random
import signal
from bisect import bisect_right
from collections import defaultdict

from gymkit.spec import Problem


def reference(events, decisions, window, delay):
    by_card = defaultdict(list)
    for card, time, amount in events:
        by_card[card].append((time, amount))
    index = {}
    for card, rows in by_card.items():
        rows.sort()
        total = [0]
        for _, amount in rows:
            total.append(total[-1] + amount)
        index[card] = ([time for time, _ in rows], total)

    out = []
    for card, t in decisions:
        times, total = index.get(card, ([], [0]))
        end = bisect_right(times, t - delay)
        start = min(bisect_right(times, t - window), end)
        since = t - times[end - 1] if end else None
        out.append([end - start, total[end] - total[start], since])
    return out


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


def case(name, seed, n, m, cards, span, window, delay, hot=0.0):
    rng = random.Random(seed)

    def card():
        return 0 if rng.random() < hot else rng.randrange(cards)

    return {"_name": name, "events": [[card(), rng.randrange(span), rng.randrange(1, 500)] for _ in range(n)],
            "decisions": [[card(), rng.randrange(span)] for _ in range(m)], "window": window, "delay": delay}


def cases():
    return [
        {"_name": "an event that has not arrived yet", "events": [[1, 100, 5], [1, 160, 7], [1, 40, 3]],
         "decisions": [[1, 170], [1, 190], [2, 190]], "window": 100, "delay": 30},
        {"_name": "both boundaries", "events": [[1, 100, 1], [1, 150, 2], [1, 200, 4]],
         "decisions": [[1, 200], [1, 210]], "window": 100, "delay": 10},
        {"_name": "the last event is older than the window", "events": [[7, 10, 9]], "decisions": [[7, 1000], [7, 10], [7, 5]],
         "window": 50, "delay": 0},
        {"_name": "window shorter than the delay", "events": [[1, 100, 1], [1, 120, 2]], "decisions": [[1, 130], [1, 200]],
         "window": 5, "delay": 20},
        case("several cards", 1, 200, 60, 8, 2000, 300, 40),
        case("100,000 events, one busy card", 2, 100_000, 100_000, 500, 5_000_000, 2_000_000, 3600, hot=0.8),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="asof_features", title="Build features without the future", difficulty="medium",
                   summary="A point-in-time join with an arrival delay and a time window.",
                   params=["events", "decisions", "window", "delay"], reference=reference, functional_cases=cases, call=call)
