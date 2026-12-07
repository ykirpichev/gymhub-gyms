"""Root harness for retry-storm: never imports /app. Makes fresh random scenarios (a scripted gateway,
latencies, policies), runs each through driver.py as uid 65534 in its own process, and compares the
trace with the contract's reference client (below), call by call. Writes /logs/verifier/reward.json."""
import json
import random
import subprocess

TIMEOUT_S = 60
RETRYABLE = {429, 502, 503, 504}
IDEMPOTENT = {"GET", "HEAD", "PUT", "DELETE"}


class Budget:
    def __init__(self, ratio=0.1, reserve=10.0):
        self.ratio, self.cap, self.tokens = ratio, reserve, reserve

    def deposit(self):
        self.tokens = min(self.cap, self.tokens + self.ratio)

    def try_spend(self):
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


def header(headers, name):
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def reference(scenario):
    """The contract (README.md), step by step."""
    p = scenario["policy"]
    t, budget, trace = [1000.0], Budget(), []
    for call in scenario["calls"]:
        events, r, outcomes = [], random.Random(call["seed"]), call["outcomes"]
        safe = call["method"] in IDEMPOTENT or (call["method"] == "POST" and header(call["headers"], "Idempotency-Key") is not None)
        budget.deposit()
        start, attempt, final = t[0], 0, None
        while True:
            out = outcomes[min(attempt, len(outcomes) - 1)]
            attempt += 1
            events.append(["send", True])
            t[0] += out["latency"]
            if out["kind"] == "error":
                if out["error"] == "ValueError":
                    final = ["raise", "ValueError"]
                    break
                final = ["raise", out["error"]]
                status, headers = None, {}
            else:
                status, headers = out["status"], out.get("headers") or {}
                final = ["return", status]
                if status not in RETRYABLE:
                    break
            if not safe or attempt >= p["max_attempts"]:
                break
            after = header(headers, "Retry-After") if status in (429, 503) else None
            if after is not None and after.isdigit():
                delay = float(int(after))
                if delay > p["max_retry_after"]:
                    break
            else:
                cap = min(p["cap"], p["base"] * 2 ** (attempt - 1))
                delay = r.uniform(0, cap)
                events.append(["rng", round(0.0, 9), round(cap, 9)])
            if t[0] + delay > start + p["deadline"]:
                break
            if not budget.try_spend():
                break
            events.append(["sleep", round(delay, 9)])
            t[0] += delay
        events.append(final)
        events.append(["unchanged", True])
        trace.append(events)
    return trace


def make(rng, calls, storm=False):
    policy = {"max_attempts": rng.choice([3, 4, 5, 6]), "base": rng.choice([0.05, 0.1, 0.2]), "cap": rng.choice([1.0, 2.0, 5.0]),
              "deadline": rng.choice([3.0, 5.0, 10.0]), "max_retry_after": rng.choice([5.0, 30.0])}
    kinds = [("ok", 200, 30), ("nf", 404, 5), ("err500", 500, 5), ("429", 429, 10), ("503", 503, 15),
             ("502", 502, 8), ("504", 504, 8), ("ConnectionError", None, 10), ("TimeoutError", None, 6), ("ValueError", None, 1)]
    if storm:  # a replica restart: nearly everything is 503 for a while
        kinds = [("503", 503, 80), ("ok", 200, 10), ("ConnectionError", None, 10)]
    weights = [k[2] for k in kinds]
    out = []
    for _ in range(calls):
        method = rng.choice(["GET", "GET", "HEAD", "PUT", "DELETE", "POST", "POST"])
        headers = {"Authorization": "Bearer x"}
        if method == "POST" and rng.random() < 0.5:
            headers[rng.choice(["Idempotency-Key", "idempotency-key", "IDEMPOTENCY-KEY"])] = f"k{rng.randrange(10**9)}"
        outcomes = []
        for _ in range(8):
            name, status, _w = rng.choices(kinds, weights)[0]
            latency = round(rng.choice([rng.uniform(0.005, 0.2), rng.uniform(0.2, 2.5)]), 6)
            if status is None:
                outcomes.append({"kind": "error", "error": name, "latency": latency})
                continue
            headers_out = {}
            if status in (429, 503, 502) and rng.random() < 0.5:
                headers_out[rng.choice(["Retry-After", "retry-after"])] = rng.choice(["1", "2", "3", "45", "0", "1.5",
                                                                                     "Wed, 21 Oct 2026 07:28:00 GMT"])
            outcomes.append({"kind": "response", "status": status, "headers": headers_out, "latency": latency})
        out.append({"method": method, "headers": headers, "outcomes": outcomes, "seed": rng.randrange(2**31)})
    return {"policy": policy, "calls": out}


def first_difference(got, want):
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return f"call {i}: got {a}, expected {b}"
    return f"{len(got)} calls traced, {len(want)} expected"


def main():
    seed = random.SystemRandom().randrange(2**63)  # fresh cases every verification
    rng = random.Random(seed)
    scenarios = [("mixed", make(rng, 150)), ("mixed_tight", make(rng, 150)), ("storm", make(rng, 400, storm=True))]
    scenarios[1][1]["policy"].update(deadline=3.0, max_retry_after=5.0)
    passed = 0
    for name, scenario in scenarios:
        try:
            proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", str(TIMEOUT_S), "python3", "-I", "/tmp/driver.py"],
                                  input=json.dumps(scenario), capture_output=True, text=True, timeout=TIMEOUT_S + 5,
                                  cwd="/tmp", env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            try:
                got = json.loads(proc.stdout.strip().splitlines()[-1])["trace"]
                want = reference(scenario)
                ok = got == want
                why = "" if ok else ": " + first_difference(got, want)
            except (IndexError, ValueError, KeyError, TypeError):
                ok, why = False, f": no result (exit {proc.returncode}) {proc.stderr[-600:].strip()}"
        except subprocess.TimeoutExpired:
            ok, why = False, f": still running after {TIMEOUT_S} s"
        print(f"{'PASS' if ok else 'FAIL'} {name}{why}"[:2000])
        passed += ok
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(scenarios) else 0, "tests_passed": passed, "tests_total": len(scenarios)}, f)


main()
