"""Grader for constrained_decode. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import random

from gymkit.spec import Problem


def reference(edges, start, accept, vocab, eos, logits):
    """Finish times by relaxing over the remaining budget: ok[r] holds the states that can finish in r tokens."""
    table = {}
    for s, c, n in edges:
        table.setdefault(s, {})[c] = n
    states = {start} | set(accept) | {e[0] for e in edges} | {e[2] for e in edges}
    moves = {}
    for s in states:
        moves[s] = {}
        for i, text in enumerate(vocab):
            here = s if text and i != eos else None
            for c in text:
                here = table.get(here, {}).get(c) if here is not None else None
            if here is not None:
                moves[s][i] = here
    ok = [set()]
    for _ in logits:
        ok.append({s for s in states if s in accept or any(n in ok[-1] for n in moves[s].values())})
    if start not in ok[len(logits)]:
        return "ValueError"
    state, out = start, []
    for t, row in enumerate(logits):
        rest = ok[len(logits) - t - 1]
        best = None
        for i, value in enumerate(row):
            fine = state in accept if i == eos else moves[state].get(i) in rest
            if fine and (best is None or value > row[best]):
                best = i
        out.append(best)
        if best == eos:
            return out
        state = moves[state][best]
    raise RuntimeError("unreachable")


def call(module, args):
    try:
        return module.solve(*args)
    except ValueError:
        return "ValueError"


def compare(got, want, case):
    if isinstance(got, str) or isinstance(want, str):
        if not isinstance(got, str) or got != want:
            raise AssertionError("no output fits, so ValueError is expected" if want == "ValueError" else
                                 f"raised ValueError, but {want} is possible")
        return
    got = list(got)
    if got != want:
        vocab = case["vocab"]
        raise AssertionError(f"got {got} {[vocab[i] for i in got if 0 <= i < len(vocab)]}\n  expected {want} {[vocab[i] for i in want]}")


_LIST = [[0, "[", 1], [1, "7", 2], [2, "7", 2], [2, "]", 3]]
_VOCAB = ["[", "]", "7", "77", "7]", "x", "<eos>"]


def _case(name, edges, start, accept, vocab, eos, logits):
    return {"_name": name, "edges": edges, "start": start, "accept": accept, "vocab": vocab, "eos": eos, "logits": logits}


def _random(n):
    rng = random.Random(n)
    size = rng.randint(3, 9)
    edges = [[s, c, rng.randrange(size)] for s in range(size) for c in "abcd" if rng.random() < 0.45]
    vocab = ["".join(rng.choice("abcd") for _ in range(rng.randint(0, 3))) for _ in range(24)]
    eos = rng.randrange(24)
    steps = rng.randint(1, 9)
    logits = [[round(rng.gauss(0, 2), 1) for _ in vocab] for _ in range(steps)]
    return _case(f"random {n}", edges, 0, sorted(rng.sample(range(size), rng.randint(1, 2))), vocab, eos, logits)


def functional_cases():
    zero = [0.0] * 7
    prefer = lambda *order: [float(order.index(i) * -1) if i in order else -99.0 for i in range(7)]  # noqa: E731
    return [
        _case("example", _LIST, 0, [3], _VOCAB, 6,
              [[0, 0, 0, 0, 0, 9, 0], [0, 0, 1, 2, 0, 9, 0], [0, 1, 5, 6, 2, 9, 0], zero]),
        _case("exactly enough steps", _LIST, 0, [3], _VOCAB, 6, [prefer(3, 0), prefer(3, 2, 4), prefer(3, 6)]),
        _case("one step short", _LIST, 0, [3], _VOCAB, 6, [zero, zero]),
        _case("no steps", _LIST, 0, [0], _VOCAB, 6, []),
        _case("eos at once", _LIST, 0, [0, 3], _VOCAB, 6, [prefer(6, 0), zero, zero]),
        _case("eos is not forced in an accepting state", [[0, "7", 0]], 0, [0], _VOCAB, 6,
              [prefer(2, 6), prefer(3, 6), prefer(6, 2), zero]),
        _case("a trap state that never accepts", [[0, "x", 1], [1, "x", 1], [0, "7", 2]], 0, [2], _VOCAB, 6, [prefer(5, 2)] * 4),
        _case("only the first character is legal", [[0, "7", 1]], 0, [1], _VOCAB, 6, [prefer(3, 4, 2), prefer(6)]),
        _case("empty tokens never move", [[0, "a", 1]], 0, [1], ["", "a", "end"], 2, [[9, 0, 0], [9, 0, 0], [9, 0, 0]]),
        _case("the text of eos has no meaning", [[0, "a", 1], [1, "a", 0]], 0, [0], ["a", "aa"], 1, [[0, 5], [0, 5], [0, 5]]),
        _case("ties go to the lower id", [[0, "a", 0], [0, "b", 0]], 0, [0], ["b", "a", "e"], 2, [[1, 1, 0], [1, 1, 1], [0, 1, 1]]),
        _case("accept cannot be reached", [[0, "a", 0]], 0, [5], ["a", "e"], 1, [[0, 0]] * 5),
    ] + [_random(n) for n in range(40)]


def build() -> Problem:
    return Problem(
        slug="constrained_decode", title="Decode under a grammar", difficulty="hard",
        summary="Mask logits with a character automaton so that greedy decoding always ends in a valid output.",
        params=["edges", "start", "accept", "vocab", "eos", "logits"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
