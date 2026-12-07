"""Replay a seeded day on the 4 workers, then a flood on one small worker, and print the SLO report.

    python3 loadtest.py            # the public seed (7)
    python3 loadtest.py --seed 11  # another day

The hidden check replays other seeds with its own copy of serve/engine.py and the same SLO.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve import admission, engine, kv_cache, metrics, scheduler  # noqa: E402

SLO = {"p99_ms": 5000, "max_wait_ms": 4000}


def replay(reqs, cfg):
    return engine.run(reqs, cfg, scheduler.Scheduler, kv_cache.BlockAllocator, admission.Admission, kv_cache.OutOfBlocks)


def report(outs, total):
    lat = sorted(x for o in outs for x in o["latencies"])
    return {
        "requests": total,
        "served": len(lat),
        "rejected": sum(o["rejected"] for o in outs),
        "cancelled": sum(o["cancelled"] for o in outs),
        "unfinished": sum(o["unfinished"] for o in outs),
        "p50_ms": round(lat[len(lat) // 2]) if lat else None,
        "p99_ms": metrics.percentile(metrics.histogram(lat), 0.99) if lat else None,
        "dashboard_p99_ms": metrics.fleet_p99([metrics.histogram(o["latencies"]) for o in outs]),
        "max_wait_ms": round(max((w for o in outs for w in o["waits"]), default=0)),
        "leaked_blocks": sum(o["leaked_blocks"] for o in outs),
        "accounting_errors": [o["accounting_error"] for o in outs if o["accounting_error"]],
    }


def slo_problems(r):
    problems = []
    if r["unfinished"]:
        problems.append(f"{r['unfinished']} requests never finished")
    if r["p99_ms"] is None or r["p99_ms"] > SLO["p99_ms"]:
        problems.append(f"p99 {r['p99_ms']} ms > {SLO['p99_ms']} ms")
    if r["max_wait_ms"] > SLO["max_wait_ms"]:
        problems.append(f"a request waited {r['max_wait_ms']} ms > {SLO['max_wait_ms']} ms to start")
    if r["leaked_blocks"] or r["accounting_errors"]:
        problems.append("KV blocks leaked or miscounted")
    if r["dashboard_p99_ms"] != r["p99_ms"]:
        problems.append(f"dashboard says p99 {r['dashboard_p99_ms']} ms, real p99 is {r['p99_ms']} ms")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    day = engine.trace(args.seed)
    day_r = report([replay(day[w::4], cfg) for w, cfg in enumerate(engine.WORKERS)], len(day))
    fl = engine.flood(args.seed)
    flood_r = report([replay(fl, engine.FLOOD)], len(fl))
    problems = [f"day: {p}" for p in slo_problems(day_r)] + [f"flood: {p}" for p in slo_problems(flood_r)]
    print(json.dumps({"day": day_r, "flood": flood_r}, indent=2))
    print("SLO met" if not problems else "SLO missed:\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
