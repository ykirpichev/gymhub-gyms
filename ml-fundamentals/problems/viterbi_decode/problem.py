import math
import signal

import numpy as np

from gymkit.spec import Problem


def reference(start, move, emit, seen):
    with np.errstate(divide="ignore"):
        start, move, emit = np.log(start), np.log(move), np.log(emit)
    score = start + emit[:, seen[0]]
    back = []
    for o in seen[1:]:
        options = score[:, None] + move
        back.append(options.argmax(axis=0))
        score = options.max(axis=0) + emit[:, o]
    s = int(score.argmax())
    if score[s] == -np.inf:
        return [None, None]
    log_prob, path = float(score[s]), [s]
    for pointers in reversed(back):
        s = int(pointers[s])
        path.append(s)
    return [path[::-1], log_prob]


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


def check(got, want, case):
    assert isinstance(got, (list, tuple)) and len(got) == 2, "return [path, log_prob]"
    path, log_prob = got
    if want[0] is None or path is None:
        assert path is None and want[0] is None and log_prob is None, f"got log probability {log_prob}, expected {want[1]}"
        return
    seen = case["seen"]
    path = [int(s) for s in path]
    assert len(path) == len(seen), f"the path has {len(path)} states for {len(seen)} observations"
    assert all(0 <= s < len(case["start"]) for s in path), "the path contains an unknown state"
    factors = [case["start"][path[0]]] + [case["move"][a][b] for a, b in zip(path, path[1:])]
    factors += [case["emit"][s][o] for s, o in zip(path, seen)]
    assert min(factors) > 0, "your path uses a transition or an emission with probability 0"
    real = math.fsum(map(math.log, factors))
    slack = 1e-6 * max(1, abs(real))
    assert real >= want[1] - slack, f"your path has log probability {real:.6f}; a path with {want[1]:.6f} exists"
    assert abs(log_prob - real) <= slack, f"log_prob is {log_prob:.6f}, but your path has {real:.6f}"


def case(name, seed, states, symbols, length, zeros=0.0, stay=0.0):
    rng = np.random.default_rng(seed)

    def table(rows, cols, diagonal=0.0):
        t = rng.dirichlet([0.7] * cols, rows) * (rng.random((rows, cols)) >= zeros) + 1e-3 * (zeros == 0)
        if rows == cols:
            t = (1 - diagonal) * t + (diagonal + 0.05) * np.eye(rows)
        t[t.sum(axis=1) == 0, 0] = 1
        return t / t.sum(axis=1, keepdims=True)

    start, move, emit = np.ones(states) / states, table(states, states, stay), table(states, symbols)
    s, seen = 0, []
    for _ in range(length):
        seen.append(int(rng.choice(symbols, p=emit[s])))
        s = int(rng.choice(states, p=move[s]))
    return {"_name": name, "start": start.tolist(), "move": move.tolist(), "emit": emit.tolist(), "seen": seen}


def cases():
    return [
        {"_name": "a car at a light", "start": [0.5, 0.5], "move": [[0.9, 0.1], [0.1, 0.9]],
         "emit": [[0.8, 0.2], [0.3, 0.7]], "seen": [1, 1, 0, 1]},
        {"_name": "one observation", "start": [0.9, 0.1], "move": [[0.5, 0.5], [0.5, 0.5]],
         "emit": [[0.1, 0.9], [0.95, 0.05]], "seen": [0]},
        {"_name": "the best state now leads nowhere", "start": [0.9, 0.1], "move": [[1.0, 0.0], [0.0, 1.0]],
         "emit": [[0.9, 0.1, 0.0], [0.1, 0.1, 0.8]], "seen": [0, 0, 2]},
        {"_name": "impossible observations", "start": [1.0, 0.0], "move": [[1.0, 0.0], [0.0, 1.0]],
         "emit": [[1.0, 0.0], [0.0, 1.0]], "seen": [0, 1]},
        case("forbidden transitions", 1, 5, 6, 300, zeros=0.4),
        case("sticky states", 2, 4, 5, 2000, stay=0.9),
        case("100,000 seconds", 3, 6, 8, 100_000, stay=0.8),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="viterbi_decode", title="Decode a day of GPS", difficulty="hard",
                   summary="Viterbi decoding in log space with backpointers.", params=["start", "move", "emit", "seen"],
                   reference=reference, functional_cases=cases, compare=check, call=call)
