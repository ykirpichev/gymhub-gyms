"""Every check of this task, as scenarios: scenario_<name>(mods, *args) -> observations (JSON).

The hidden check runs each scenario twice, against your code and against its reference, and compares the
observations; cases.json (hidden) picks the arguments, and examples.json holds public ones with their
expected results (python3 check.py runs them). A part's scenarios touch only that part's module: the
others are replaced by sim/ fakes, so each part is scored on its own. The system scenario runs the whole
engine with all five parts.
"""
import importlib
import random

from sim import engine, fakes, model, rng, vocab, workload  # noqa: F401  (imported before /app is on the path)
from sim.errors import OutOfBlocks  # noqa: F401

PACKAGE = "serve"
PART_WEIGHTS = {"blocks": 0.15, "prefix": 0.15, "spec": 0.15, "stream": 0.15, "scheduler": 0.15}
SYSTEM_WEIGHT = 0.25


class Loader:
    def __call__(self, name):
        return importlib.import_module(f"{PACKAGE}.{name}")


def _call(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001  (which exception is part of the contract)
        return {"raised": type(exc).__name__}


# ---- blocks ---------------------------------------------------------------------------------------------
def scenario_blocks_ops(mods, seed, n_blocks, n_ops):
    pool = mods("blocks").BlockPool(n_blocks)
    r = random.Random(f"blocks:{seed}")
    held, log = [], []
    ops = ["alloc"] * 5 + ["ref"] * 3 + ["release"] * 4 + ["writable"] * 4 + ["refcount", "free_count", "bad"]
    for _ in range(n_ops):
        op = r.choice(ops)
        if op == "alloc":
            got = _call(pool.alloc)
            if isinstance(got, int):
                held.append(got)
        elif op == "ref" and held:
            b = r.choice(held)
            got = [b, _call(pool.ref, b)]
            held.append(b)
        elif op == "release" and held:
            b = held.pop(r.randrange(len(held)))
            got = [b, _call(pool.release, b)]
        elif op == "writable" and held:
            i = r.randrange(len(held))
            got = [held[i], _call(pool.writable, held[i])]
            if isinstance(got[1], (tuple, list)) and len(got[1]) == 2:
                held[i] = got[1][0]
        elif op == "refcount":
            b = r.randrange(n_blocks + 1)
            got = [b, _call(pool.refcount, b)]
        elif op == "bad":
            b = r.choice([x for x in range(-1, n_blocks + 1) if x not in held])
            got = [b, _call(r.choice([pool.release, pool.ref]), b)]
        else:
            got = _call(pool.free_count)
        log.append([op, got])
    log.append(["end", _call(pool.free_count), [_call(pool.refcount, b) for b in range(n_blocks)]])
    return log


# ---- prefix ---------------------------------------------------------------------------------------------
def scenario_prefix_hash(mods, vectors):
    return [mods("prefix").block_hash(parent, tokens) for parent, tokens in vectors]


def scenario_prefix_ops(mods, seed, block_size, n_ops):
    pool = fakes.FakePool()
    cache = mods("prefix").PrefixCache(pool, block_size)
    r = random.Random(f"prefix:{seed}")
    families = [[r.randrange(4) for _ in range(block_size * r.randrange(1, 4) + r.randrange(block_size))] for _ in range(4)]
    live, log = [], []

    def tokens():
        base = r.choice(families) if r.random() < 0.8 else []
        return base + [r.randrange(4) for _ in range(r.randrange(0, 2 * block_size + 2))] or [r.randrange(4)]

    for _ in range(n_ops):
        op = r.choice(["seq", "seq", "seq", "done", "done", "peek", "evict", "count"])
        if op == "seq":
            toks = tokens()
            matched = cache.match(list(toks))
            table = list(matched) + [pool.alloc() for _ in range(-(-len(toks) // block_size) - len(matched))]
            cache.insert(list(toks), list(table))
            live.append(table)
            log.append(["seq", len(toks), list(matched)])
        elif op == "done" and live:
            for block in live.pop(r.randrange(len(live))):
                pool.release(block)
            log.append(["done"])
        elif op == "peek":
            log.append(["peek", cache.peek(tokens())])
        elif op == "evict":
            log.append(["evict", list(cache.evict(r.randrange(1, 4)))])
        else:
            log.append(["count", len(cache), cache.evictable()])
    log.append(["refcounts", sorted([b, c] for b, c in pool.counts.items() if c)])
    return log


# ---- spec -----------------------------------------------------------------------------------------------
def _u(r):
    den = r.choice([2, 3, 4, 7, 1 << 20])
    return [r.randrange(den), den]


def scenario_spec_cases(mods, seed, n):
    spec = mods("spec")
    r = random.Random(f"spec:{seed}")
    out = []
    for _ in range(n):
        size = r.randrange(2, 7)

        def row():
            w = [r.choice([0, 0, 1, 2, 3, 5, 8]) for _ in range(size)]
            if not any(w):
                w[r.randrange(size)] = r.randrange(1, 4)
            return w

        k = r.randrange(0, 5)
        q_rows = [row() for _ in range(k)]
        p_rows = [row() for _ in range(k + 1)]
        for i in range(k):
            if r.random() < 0.2:
                p_rows[i] = [x * 3 for x in q_rows[i]]  # same distribution, other scale: the residual is all 0
        draft = [spec.sample(q, _u(r)) if r.random() < 0.9 else r.randrange(size) for q in q_rows]
        uniforms = [_u(r) for _ in range(k + 1)]
        out.append(_call(spec.verify, list(draft), [list(x) for x in q_rows], [list(x) for x in p_rows], [tuple(u) for u in uniforms]))
        w = row()
        out.append(_call(spec.sample, w, tuple(_u(r))))
    return out


# ---- stream ---------------------------------------------------------------------------------------------
TRICKY = [
    [["END"], [b"E", b"N", b"D", b"x"]],
    [["END"], [b"EN", b"EN", b"D"]],
    [["\n\n", "END"], [b"ok", b"\n", b"no", b"\n", b"\n", b"x"]],
    [["é!"], [b"caf", b"\xc3", b"\xa9", b"!"]],
    [["é!"], [b"caf", b"\xc3", b"\xa9", b"?"]],
    [[], [b"\xc3", b"x", b"\xe2\x86", b"\x92", b"\xf0\x9f", b"\x9a"]],
    [["</s>"], [b"<", b"/", b"s>", b"more"]],
    [["</s>", "/x"], [b"<", b"/", b"x"]],
    [["→?"], [b"\xe2", b"\x86", b"\x92", b"?"]],
    [["ab"], [b"a", b"\xff", b"b"]],
]


def _stream_case(mods, stops, chunks, extra_after_stop=True):
    dec = mods("stream").Decoder(list(stops))
    sent = [_call(dec.push, bytes(c)) for c in chunks]
    if extra_after_stop:
        sent.append(_call(dec.push, b"END"))
    sent.append(["flush", _call(dec.flush), bool(dec.stopped)])
    return sent


def scenario_stream_tricky(mods):
    return [_stream_case(mods, stops, chunks) for stops, chunks in TRICKY]


def scenario_stream_cases(mods, seed, n):
    r = random.Random(f"stream:{seed}")
    pieces = vocab.TOKENS + [b"\xff", b"\xc3\xc3", b"a", b"b", b"ab"]
    out = []
    for _ in range(n):
        stops = r.sample(workload.STOPS + ["ab", "aab", "NDEN", "\n"], r.randrange(0, 3))
        chunks = [r.choice(pieces) for _ in range(r.randrange(1, 30))]
        out.append(_stream_case(mods, stops, chunks, extra_after_stop=r.random() < 0.5))
    return out


# ---- scheduler -------------------------------------------------------------------------------------------
POLICY_EXAMPLES = [
    [[{"id": "a", "tier": "batch", "arrival": 0, "admitted_at": 5, "need": 2, "held": 6},
      {"id": "b", "tier": "interactive", "arrival": 0, "admitted_at": 7, "need": 1, "held": 4}],
     [{"id": "c", "tier": "interactive", "arrival": 9, "need": 3}, {"id": "d", "tier": "batch", "arrival": 2, "need": 2}], 1],
    [[{"id": "a", "tier": "batch", "arrival": 0, "admitted_at": 1, "need": 0, "held": 5}],
     [{"id": "e", "tier": "interactive", "arrival": 6, "need": 4}, {"id": "f", "tier": "interactive", "arrival": 8, "need": 1}], 2],
    [[{"id": "a", "tier": "batch", "arrival": 0, "admitted_at": 1, "need": 0, "held": 5}],
     [{"id": "e", "tier": "interactive", "arrival": 9, "need": 4}, {"id": "f", "tier": "interactive", "arrival": 8, "need": 1}], 2],
]


def _plan(mods, running, waiting, free, step, config):
    import copy
    import json

    args = copy.deepcopy([running, waiting, free, step, config])
    got = _call(mods("scheduler").plan, *copy.deepcopy(args))
    if isinstance(got, dict) and "raised" not in got:
        got = {"preempt": list(got.get("preempt") or []), "admit": list(got.get("admit") or [])}
    return json.loads(json.dumps(got))


def scenario_scheduler_policy_examples(mods):
    config = {"max_running": 4, "starve_after": 20, "rescue_after": 3}
    return [_plan(mods, running, waiting, free, 10, config) for running, waiting, free in POLICY_EXAMPLES]


def scenario_scheduler_cases(mods, seed, n):
    r = random.Random(f"scheduler:{seed}")
    out = []
    for _ in range(n):
        step = r.randrange(5, 60)
        config = {"max_running": r.randrange(1, 6), "starve_after": r.randrange(2, 30), "rescue_after": r.randrange(0, 8)}
        ids = r.sample(range(100), 14)
        running = [{"id": ids.pop(), "tier": r.choice(["batch", "interactive"]), "arrival": 0,
                    "admitted_at": r.randrange(0, step), "need": r.randrange(0, 5), "held": r.randrange(0, 9)}
                   for _ in range(r.randrange(0, min(config["max_running"], 5) + 1))]
        for x in running:
            x["arrival"] = r.randrange(0, x["admitted_at"] + 1)
            if r.random() < 0.25 and running:
                x["admitted_at"] = running[0]["admitted_at"]  # ties
        waiting = [{"id": ids.pop(), "tier": r.choice(["batch", "batch", "interactive"]),
                    "arrival": r.randrange(0, step + 1), "need": r.randrange(0, 7)} for _ in range(r.randrange(0, 7))]
        for x in waiting:
            if r.random() < 0.2 and waiting:
                x["arrival"] = waiting[0]["arrival"]
        r.shuffle(running)
        r.shuffle(waiting)
        free = r.randrange(0, 12)
        out.append(_plan(mods, running, waiting, free, step, config))
    return out


# ---- the whole engine -------------------------------------------------------------------------------------
def scenario_system(mods, seed, config_name, count=28):
    return engine.Engine(mods, dict(workload.CONFIGS[config_name]), seed).run(workload.requests(seed, count))


def judge_system(observed, seed, config_name, count=28):
    cfg = workload.CONFIGS[config_name]
    if observed["free_blocks"] + observed["cache_only"] != cfg["n_blocks"]:
        return [f"{cfg['n_blocks'] - observed['free_blocks'] - observed['cache_only']} KV blocks leaked"]
    return []
