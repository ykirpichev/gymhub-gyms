"""Root harness for fleet-latency-p99: never imports /app. Sends fleets to driver.py (uid 65534),
compares with the reference below and writes /logs/verifier/reward.json."""
import json
import math
import random
import subprocess
from fractions import Fraction


def reference(hists, q):
    if not hists:
        return "ValueError"
    le = hists[0]["le"]
    if any(h["le"] != le for h in hists):
        return "ValueError"
    counts = [sum(h["count"][i] for h in hists) for i in range(len(le))]
    n = counts[-1]
    if n == 0:
        return None
    rank = max(1, math.ceil(Fraction(str(q)) * n))
    for bound, c in zip(le, counts):
        if c >= rank:
            return "inf" if bound == "+Inf" else float(bound)
    return "inf"


LE = [5, 10, 25, 50, 100, 250, 500, 1000, 2500, "+Inf"]


def hist(name, per_bucket, le=LE):
    out, run = [], 0
    for c in per_bucket:
        run += c
        out.append(run)
    return {"replica": name, "le": list(le), "count": out}


def random_fleet(rng, le=LE):
    fleet = []
    for r in range(rng.randint(1, 30)):
        n = rng.choice([0, rng.randint(1, 50), rng.randint(100, 20000)])
        mu, sigma = rng.choice([(2.5, 0.4), (3.0, 0.6), (4.5, 0.8), (6.5, 0.7)])
        per = [0] * len(le)
        for _ in range(n):
            x = rng.lognormvariate(mu, sigma)
            per[next(i for i, b in enumerate(le) if b == "+Inf" or x <= b)] += 1
        fleet.append(hist(f"r{r}", per, le))
    return fleet


def cases(rng):
    big = hist("big", [0, 9000, 900, 90, 10, 0, 0, 0, 0, 0])
    small_slow = hist("small", [0, 0, 0, 0, 0, 0, 0, 10, 90, 0])
    yield "weighted_not_averaged", [big, small_slow], 0.99
    yield "single_replica_median", [hist("a", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])], 0.5
    yield "rank_at_least", [hist("a", [50, 50, 0, 0, 0, 0, 0, 0, 0, 0])], 0.5
    yield "float_rank_exact", [hist("a", [7, 93, 0, 0, 0, 0, 0, 0, 0, 0])], 0.07
    yield "q_one", [hist("a", [5, 0, 0, 0, 0, 0, 0, 0, 0, 1])], 1.0
    yield "tiny_q", [hist("a", [0, 3, 0, 0, 0, 0, 0, 0, 0, 0])], 0.001
    yield "inf_bucket", [hist("a", [0, 0, 0, 0, 0, 0, 0, 0, 0, 4])], 0.5
    yield "no_requests", [hist("a", [0] * 10), hist("b", [0] * 10)], 0.99
    yield "empty_fleet", [], 0.5
    yield "mismatched_buckets", [hist("a", [1] * 10), hist("b", [1] * 9, LE[:8] + [5000, "+Inf"])], 0.5
    yield "idle_replicas_ignored", [hist("a", [0] * 10), hist("b", [0, 0, 10, 0, 0, 0, 0, 0, 0, 0])], 0.9
    for i in range(30):
        le = LE if i % 3 else [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, "+Inf"]
        yield f"random_{i}", random_fleet(rng, le), rng.choice([0.5, 0.9, 0.95, 0.99, 0.999, 0.07, 0.3, 1.0, 0.01])


def main():
    all_cases = list(cases(random.Random()))  # unseeded: fresh fleets every verification
    stdin = "".join(json.dumps({"histograms": h, "q": q}) + "\n" for _, h, q in all_cases)
    try:
        proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                               "timeout", "-s", "KILL", "30", "python3", "-I", "/tmp/driver.py"], input=stdin,
                              capture_output=True, text=True, timeout=35, cwd="/tmp",
                              env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        answers, stderr = proc.stdout.splitlines(), proc.stderr
    except subprocess.TimeoutExpired:
        answers, stderr = [], "timed out"
    passed = 0
    for i, (name, h, q) in enumerate(all_cases):
        want = reference(h, q)
        try:
            got = json.loads(answers[i])
        except (IndexError, ValueError):
            got = "no answer"
        ok = got == want and type(got) is type(want)
        print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f" (q={q}): expected {want!r}, got {got!r}"))
        passed += ok
    if passed < len(all_cases) and stderr:
        print(stderr[-1000:])
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(all_cases) else 0, "tests_passed": passed, "tests_total": len(all_cases)}, f)


main()
