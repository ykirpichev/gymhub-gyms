"""Runs as uid 65534: the only process that imports the participant's code. Runs one scenario (argv[1])
and prints one JSON line of observations. The serving loop is the verifier's own copy (/tmp/slo/engine.py),
never the workspace's."""
import importlib.util
import json
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, "/app")
from serve import admission, kv_cache, metrics, scheduler  # noqa: E402

spec = importlib.util.spec_from_file_location("verifier_engine", "/tmp/slo/engine.py")
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


def R(i, arrival, prompt, max_new=10):
    return NS(id=i, arrival=arrival, prompt=prompt, max_new=max_new)


def ids(batch):
    return [r.id for r in batch]


# --- part: scheduler ---------------------------------------------------------------------------
def scheduler_order():
    s = scheduler.Scheduler(4096)
    for r in (R(3, 30.0, 10), R(1, 10.0, 500), R(2, 20.0, 20), R(0, 20.0, 30)):
        s.add(r)
    n = len(s)
    return {"order": ids(s.next_batch(10_000)), "len_before": n, "len_after": len(s)}


def scheduler_no_overtake():
    s = scheduler.Scheduler(4096)
    for r in (R(1, 1.0, 3000), R(2, 2.0, 100), R(3, 3.0, 100)):
        s.add(r)
    small = ids(s.next_batch(2000))
    big = ids(s.next_batch(4000))
    return {"small": small, "big": big, "left": len(s)}


def scheduler_cap_and_putback():
    s = scheduler.Scheduler(1000)
    for i in range(6):
        s.add(R(i, float(i), 300))
    first = s.next_batch(10_000)  # capped at 1000 tokens: 3 requests
    s.add(first[1])  # preempted: back in its place
    second = ids(s.next_batch(10_000))
    return {"first": ids(first), "second": second}


# --- part: kv_cache -----------------------------------------------------------------------------
def kv_blocks():
    a = kv_cache.BlockAllocator(10, 16)
    return {"bf": [a.blocks_for(t) for t in (0, 1, 15, 16, 17, 32, 33)]}


def kv_alloc_grow_release():
    a = kv_cache.BlockAllocator(10, 16)
    a.allocate("x", 17)  # 2 blocks
    after_alloc = a.free_blocks
    a.grow("x", 32)  # still 2
    same = a.free_blocks
    a.grow("x", 49)  # 4
    grown = a.free_blocks
    a.release("x")
    released = a.free_blocks
    a.release("x")
    a.release("nobody")
    return {"seq": [after_alloc, same, grown, released, a.free_blocks]}


def kv_out_of_blocks():
    a = kv_cache.BlockAllocator(4, 16)
    a.allocate("a", 40)  # 3 blocks
    errs = []
    try:
        a.allocate("b", 20)  # needs 2, 1 free
    except kv_cache.OutOfBlocks:
        errs.append("allocate")
    try:
        a.grow("a", 70)  # needs 5 in total
    except kv_cache.OutOfBlocks:
        errs.append("grow")
    free_mid = a.free_blocks
    a.release("b")  # never held anything
    a.release("a")
    return {"errs": errs, "free_mid": free_mid, "free_end": a.free_blocks}


# --- part: metrics ------------------------------------------------------------------------------
def metrics_fleet():
    fast = metrics.histogram([40] * 990 + [180] * 10)
    slow = metrics.histogram([400] * 90 + [2500] * 10)
    empty = metrics.histogram([])
    merged = metrics.histogram([40] * 990 + [180] * 10 + [400] * 90 + [2500] * 10)
    return {"fleet": metrics.fleet_p99([fast, slow, empty]), "merged": metrics.percentile(merged, 0.99),
            "one": metrics.fleet_p99([slow]), "none": metrics.fleet_p99([empty]),
            "uneven": metrics.fleet_p99([metrics.histogram([100] * 50), metrics.histogram([1000] * 10 + [60] * 290)])}


# --- part: admission ----------------------------------------------------------------------------
class StubAllocator:
    num_blocks, block_size = 100, 16

    def blocks_for(self, tokens):
        return -(-tokens // 16)


def admission_rules():
    a = admission.Admission(8, StubAllocator(), 1024)
    ok = lambda p, n, q=0: bool(a.admit(NS(id=1, arrival=0.0, prompt=p, max_new=n), q))  # noqa: E731
    return {"normal": ok(100, 100), "queue_almost": ok(100, 100, 7), "queue_full": ok(100, 100, 8),
            "queue_over": ok(100, 100, 9), "prompt_eq": ok(1024, 10), "prompt_over": ok(1025, 1),
            "kv_eq": ok(1000, 600) and ok(1024, 576), "kv_over": ok(1000, 601)}


# --- the system: the verifier's serving loop with the team's parts ----------------------------
def system():
    seeds = [int(s) for s in sys.argv[2].split(",")]
    runs = []
    for seed in seeds:
        day = engine.trace(seed)
        for w, cfg in enumerate(engine.WORKERS):
            runs.append(("day", seed, w, day[w::4], cfg))
        runs.append(("flood", seed, 0, engine.flood(seed), engine.FLOOD))
    out = []
    for kind, seed, worker, reqs, cfg in runs:
        o = engine.run(reqs, cfg, scheduler.Scheduler, kv_cache.BlockAllocator, admission.Admission, kv_cache.OutOfBlocks)
        out.append({"kind": kind, "seed": seed, "worker": worker, "requests": len(reqs),
                    "latencies": [round(x, 3) for x in o["latencies"]], "max_wait": max(o["waits"], default=0.0),
                    "unfinished": o["unfinished"], "leaked": o["leaked_blocks"], "accounting": o["accounting_error"],
                    "dashboard": metrics.fleet_p99([metrics.histogram(o["latencies"])]) if kind == "flood" else None})
    # the dashboard of each day: the team's fleet_p99 over the four workers' histograms
    dash = {}
    for seed in seeds:
        hist = [metrics.histogram(r["latencies"]) for r in out if r["kind"] == "day" and r["seed"] == seed]
        dash[str(seed)] = metrics.fleet_p99(hist)
    return {"runs": out, "dashboard": dash}


print(json.dumps(globals()[sys.argv[1]]()), flush=True)
