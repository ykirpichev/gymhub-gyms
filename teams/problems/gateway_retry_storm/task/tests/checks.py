"""Every check of this task, as scenarios: scenario_<name>(mods, *args) -> observations (JSON).

The hidden check runs each scenario twice, against your code and against its reference, and compares the
observations; cases.json (hidden) picks the arguments, and examples.json holds public ones with their
expected results (python3 check.py runs them). A part's scenarios touch only that part's module, so each
part is scored on its own. The system scenario runs the whole gateway through replica incidents with
all four parts.
"""
import copy
import importlib
import json
import random

from sim import gateway  # noqa: F401  (imported before /app is on the path)

PACKAGE = "gw"
PART_WEIGHTS = {"ring": 0.2, "limiter": 0.2, "breaker": 0.2, "retry": 0.2}
SYSTEM_WEIGHT = 0.2


class Loader:
    def __call__(self, name):
        return importlib.import_module(f"{PACKAGE}.{name}")


def _call(fn, *args):
    try:
        return json.loads(json.dumps(fn(*args)))
    except Exception as exc:  # noqa: BLE001  (which exception is part of the contract)
        return {"raised": type(exc).__name__}


# ---- ring -----------------------------------------------------------------------------------------------
def scenario_ring_cases(mods, seed, n):
    ring = mods("ring")
    r = random.Random(f"ring:{seed}")
    out = [["points", [_call(ring.point, s) for s in ["", "a", "sys-1", "r0#0", "café", "\U0001f680", "x" * 50]]]]
    for _ in range(n):
        names = r.sample(["r0", "r1", "r2", "r3", "r4", "r5", "gpu-a", "gpu-b"], r.randrange(1, 7))
        ring_ = ring.Ring(list(names), r.randrange(1, 12))
        for _ in range(5):
            up = sorted(x for x in names if r.random() < 0.8)
            loads = {x: r.randrange(0, 9) for x in names if r.random() < 0.9}
            c = r.choice([[5, 4], [1, 1], [3, 2], [2, 1]])
            key = r.choice(["sys-%d" % r.randrange(20), "user-%d" % r.randrange(1000), ""])
            out.append([key, _call(ring_.pick, key, dict(loads), list(up), *c)])
    return out


# ---- limiter --------------------------------------------------------------------------------------------
def scenario_limiter_cases(mods, seed, n):
    lim_mod = mods("limiter")
    r = random.Random(f"limiter:{seed}")
    limits = {t: {"capacity": r.randrange(10, 500), "per_tick": r.randrange(1, 60)} for t in ("a", "b", "c")}
    lim = lim_mod.Limiter(copy.deepcopy(limits))
    out, now = [], 0
    for _ in range(n):
        now += r.choice([0, 0, 1, 1, 2, 5, 20])
        when = now - r.randrange(1, 4) if r.random() < 0.08 else now
        tenant = r.choice(["a", "b", "c", "d"])
        if r.random() < 0.8:
            cost = r.randrange(0, (limits.get(tenant) or {"capacity": 100})["capacity"] + 40)
            out.append(["take", tenant, cost, when, _call(lim.take, tenant, cost, when)])
        else:
            out.append(["level", tenant, when, _call(lim.level, tenant, when)])
    return out


# ---- breaker --------------------------------------------------------------------------------------------
def scenario_breaker_cases(mods, seed, n):
    br_mod = mods("breaker")
    r = random.Random(f"breaker:{seed}")
    out = []
    for _ in range(n // 40 + 1):
        b = br_mod.Breaker(r.randrange(1, 5), r.randrange(1, 6), r.randrange(4, 40))
        now, probes = 0, []
        for _ in range(40):
            now += r.choice([0, 1, 1, 2, 3, 8])
            op = r.choice(["allow", "allow", "record", "record", "state"])
            if op == "allow":
                got = _call(b.allow, now)
                if got == "probe":
                    probes.append(now)
                out.append(["allow", now, got])
            elif op == "record":
                probe = bool(probes) and r.random() < 0.7
                if probe:
                    probes.pop()
                ok = r.random() < 0.45
                out.append(["record", now, ok, probe, _call(b.record, ok, now, probe)])
            else:
                out.append(["state", now, _call(b.state, now)])
    return out


# ---- retry ----------------------------------------------------------------------------------------------
def _req(**kw):
    base = {"id": 1, "tier": "batch", "attempts": 1, "deadline": 200, "streamed": 0, "idempotent": False, "free_retries_used": 0}
    base.update(kw)
    return base


def _err(kind, retry_after=None):
    return {"kind": kind, "retry_after": retry_after, "replica": "r0"}


def scenario_retry_examples(mods):
    retry = mods("retry")
    b = retry.Budget(50, 1, 10)
    for _ in range(4):
        b.spend(10)
    out = [["level", _call(b.level)]]
    b2 = retry.Budget(50, 1, 10)
    b2.spend(38)
    cases = [(_req(), _err("unavailable")), (_req(id=2), _err("unavailable")),
             (_req(id=3, tier="interactive"), _err("overloaded", 7)),
             (_req(id=4, tier="interactive", attempts=2, streamed=3, free_retries_used=1), _err("timeout")),
             (_req(id=5, attempts=2, deadline=103), _err("unavailable"))]
    for request, error in cases:
        out.append([_call(retry.decide, request, error, 100, b2), _call(b2.level)])
    return out


def scenario_retry_cases(mods, seed, n):
    retry = mods("retry")
    r = random.Random(f"retry:{seed}")
    b = retry.Budget(r.randrange(10, 60), r.randrange(1, 4), r.choice([5, 10]))
    out = []
    for _ in range(n):
        if r.random() < 0.5:
            b.deposit()
        request = _req(id=r.randrange(1000), tier=r.choice(["interactive", "batch"]), attempts=r.randrange(1, 5),
                       deadline=r.randrange(95, 140), streamed=r.choice([0, 0, 0, 2]), idempotent=r.random() < 0.4,
                       free_retries_used=r.choice([0, 0, 1]))
        error = _err(r.choice(["unavailable", "overloaded", "timeout", "internal", "internal", "bad_request", "too_large", "eof"]),
                     r.choice([None, None, 1, 5, 30]))
        now = r.randrange(90, 130)
        before = json.dumps([request, error])
        out.append([_call(retry.decide, request, error, now, b), _call(b.level), json.dumps([request, error]) == before])
    return out


# ---- the whole gateway ------------------------------------------------------------------------------------
def scenario_system(mods, seed, count):
    return gateway.Gateway(mods, seed, count).run()
