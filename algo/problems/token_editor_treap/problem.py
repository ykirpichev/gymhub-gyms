import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 70, "rust": 70}


def reference(tokens, ops):
    seq = list(tokens)
    out = []
    for op in ops:
        kind = op[0]
        if kind == "insert":
            seq.insert(op[1], op[2])
        elif kind == "erase":
            del seq[op[1]]
        elif kind == "reverse":
            l, r = op[1], op[2]
            seq[l:r + 1] = seq[l:r + 1][::-1]
        else:
            out.append(sum(seq[op[1]:op[2] + 1]))
    return out


def _stream(seed, n, m, name):
    rng = random.Random(seed)
    length = n
    tokens = [rng.randint(0, 50_000) for _ in range(n)]
    ops = []
    for _ in range(m):
        r = rng.random()
        if r < 0.25 or length == 0:
            ops.append(["insert", rng.randint(0, length), rng.randint(0, 50_000)])
            length += 1
        elif r < 0.4:
            ops.append(["erase", rng.randrange(length)])
            length -= 1
        else:
            l = rng.randrange(length)
            ops.append(["reverse" if r < 0.7 else "sum", l, rng.randint(l, length - 1)])
    return {"_name": name, "tokens": tokens, "ops": ops}


def functional_cases():
    return [
        {"_name": "example", "tokens": [5, 1, 4], "ops": [["insert", 1, 9], ["reverse", 0, 2], ["sum", 1, 3], ["erase", 0], ["insert", 3, 2], ["reverse", 1, 3], ["sum", 0, 1]]},
        {"_name": "empty start", "tokens": [], "ops": [["insert", 0, 3], ["insert", 0, 1], ["insert", 2, 7], ["sum", 0, 2], ["sum", 1, 1]]},
        {"_name": "erase down to empty", "tokens": [1, 2], "ops": [["erase", 1], ["erase", 0], ["insert", 0, 4], ["sum", 0, 0]]},
        {"_name": "reverse one token and everything", "tokens": [1, 2, 3, 4, 5], "ops": [["reverse", 2, 2], ["reverse", 0, 4], ["sum", 0, 1], ["sum", 3, 4]]},
        {"_name": "nested reversals", "tokens": [1, 2, 3, 4, 5, 6, 7, 8], "ops": [["reverse", 1, 6], ["reverse", 2, 4], ["reverse", 0, 7], ["sum", 0, 2], ["sum", 5, 7], ["reverse", 3, 3], ["sum", 3, 4]]},
        _stream(1, 6, 40, "random n=6"),
        _stream(2, 200, 500, "random n=200"),
        _stream(3, 3000, 3000, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _stream(seed, 20_000, 20_000, "perf")


def build() -> Problem:
    return Problem(
        slug="token_editor_treap",
        title="A token sequence editor (implicit treap)",
        difficulty="hard",
        summary="A treap keyed by position: split and merge give insert, erase, range reverse and range sum in O(log n) expected time.",
        params=["tokens", "ops"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["data structures", "treap", "split and merge"],
    )
