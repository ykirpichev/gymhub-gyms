"""Root harness for inference_slo (a team task): never imports /app. Runs each scenario of driver.py as
uid 65534 in its own process with a timeout, checks the observations, and writes /logs/verifier/reward.json
with one score per part, the system score and the reward:

    part_<id>  1 when every check of that part passes (its own module, through its public interface)
    system     1 when every part passes and the verifier's serving loop, with the team's four modules, meets
               the SLO on hidden days (not run while a part fails: fail fast)
    reward     0.2 per part + 0.2 for the system
"""
import json
import subprocess

SEEDS = "101,113,127"
SLO_P99_MS, SLO_WAIT_MS = 5000, 4000
BUCKETS_MS = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 20000, 60000]


def histogram(values):
    counts = [0] * len(BUCKETS_MS)
    for v in values:
        for i, bound in enumerate(BUCKETS_MS):
            if v <= bound or i == len(BUCKETS_MS) - 1:
                counts[i] += 1
                break
    return counts


def percentile(counts, q):
    total = sum(counts)
    if total == 0:
        return None
    rank = -(-q * total // 1)
    seen = 0
    for bound, count in zip(BUCKETS_MS, counts):
        seen += count
        if seen >= rank:
            return bound
    return BUCKETS_MS[-1]


def p99(values):
    return percentile(histogram(values), 0.99)


PARTS = {
    "scheduler": {
        "scheduler_order": lambda r: r == {"order": [1, 0, 2, 3], "len_before": 4, "len_after": 0},
        "scheduler_no_overtake": lambda r: r == {"small": [], "big": [1, 2, 3], "left": 0},
        "scheduler_cap_and_putback": lambda r: r == {"first": [0, 1, 2], "second": [1, 3, 4]},
    },
    "kv_cache": {
        "kv_blocks": lambda r: r["bf"] == [0, 1, 1, 1, 2, 2, 3],
        "kv_alloc_grow_release": lambda r: r["seq"] == [8, 8, 6, 10, 10],
        "kv_out_of_blocks": lambda r: r == {"errs": ["allocate", "grow"], "free_mid": 1, "free_end": 4},
    },
    "metrics": {
        "metrics_fleet": lambda r: r == {
            "fleet": p99([40] * 990 + [180] * 10 + [400] * 90 + [2500] * 10),
            "merged": p99([40] * 990 + [180] * 10 + [400] * 90 + [2500] * 10),
            "one": p99([400] * 90 + [2500] * 10), "none": None,
            "uneven": p99([100] * 50 + [1000] * 10 + [60] * 290)},
    },
    "admission": {
        "admission_rules": lambda r: r == {"normal": True, "queue_almost": True, "queue_full": False,
                                           "queue_over": False, "prompt_eq": True, "prompt_over": False,
                                           "kv_eq": True, "kv_over": False},
    },
}


def system_ok(r):
    problems = []
    for seed in SEEDS.split(","):
        for kind in ("day", "flood"):
            runs = [x for x in r["runs"] if x["seed"] == int(seed) and x["kind"] == kind]
            lat = [v for x in runs for v in x["latencies"]]
            real = p99(lat)
            if any(x["unfinished"] for x in runs):
                problems.append(f"{kind}: requests never finished")
            if real is None or real > SLO_P99_MS:
                problems.append(f"{kind}: p99 {real} ms over {SLO_P99_MS} ms")
            if max(x["max_wait"] for x in runs) > SLO_WAIT_MS:
                problems.append(f"{kind}: a request waited over {SLO_WAIT_MS} ms to start")
            if any(x["leaked"] or x["accounting"] for x in runs):
                problems.append(f"{kind}: KV blocks leaked or miscounted")
            if kind == "day" and r["dashboard"].get(seed) != real:
                problems.append("day: the dashboard's fleet p99 is not the real p99")
    return sorted(set(problems))


def run(name, *args, timeout=15):
    proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                           "timeout", "-s", "KILL", str(timeout), "python3", "-I", "/tmp/slo/driver.py", name, *args],
                          capture_output=True, text=True, timeout=timeout + 5, cwd="/tmp",
                          env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads(proc.stdout.strip().splitlines()[-1]), proc


def check(name, ok_fn, *args, timeout=15):
    try:
        result, proc = run(name, *args, timeout=timeout)
        verdict = ok_fn(result)
        ok = verdict is True or verdict == []
        why = "" if ok else (f": {'; '.join(verdict)}" if isinstance(verdict, list) else "")
    except subprocess.TimeoutExpired:
        ok, why = False, f": still running after {timeout} s"
    except (IndexError, ValueError, KeyError, TypeError) as exc:
        ok, why = False, f": no usable result ({type(exc).__name__})"
    print(f"{'PASS' if ok else 'FAIL'} {name}{why}")
    return ok


def main():
    scores = {}
    for part, checks in PARTS.items():
        scores[f"part_{part}"] = int(all([check(name, fn) for name, fn in checks.items()]))
    if all(scores.values()):
        scores["system"] = int(check("system", system_ok, SEEDS, timeout=120))
    else:
        print("SKIP system: a part still fails")
        scores["system"] = 0
    scores["reward"] = round(0.2 * sum(scores.values()), 4)
    print(json.dumps(scores))
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(scores, f)


main()
