"""Root harness for batch-scheduler: never imports /app. Makes fresh random workloads (chat traffic, long
RAG prompts, a tight KV cache that forces preemption, requests that can never fit), runs each through
driver.py as uid 65534 in its own process, and compares every step's plan with the contract's reference
scheduler (/tests/reference.py). Writes /logs/verifier/reward.json."""
import json
import random
import subprocess
import sys

sys.path.insert(0, "/tests")
from reference import Scheduler  # noqa: E402

TIMEOUT_S = 60


def make(rng, kind):
    bs = rng.choice([4, 8, 16])
    if kind == "tight_kv":
        config = {"total_blocks": rng.randint(12, 24), "block_size": bs, "max_batch_tokens": 256, "max_running": 8}
    else:
        config = {"total_blocks": rng.randint(48, 160), "block_size": bs, "max_batch_tokens": rng.choice([128, 256, 512]),
                  "max_running": rng.choice([4, 8, 16])}
    arrivals, n = {}, 0
    for step in range(rng.randint(30, 80)):
        for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
            n += 1
            if kind == "long_prompts" and rng.random() < 0.25:
                prompt = rng.randint(config["max_batch_tokens"] // 2, config["max_batch_tokens"])
            else:
                prompt = rng.randint(1, 40)
            new = rng.randint(1, 60)
            if kind == "rejects" and rng.random() < 0.15:
                prompt = rng.choice([0, config["max_batch_tokens"] + rng.randint(1, 50), prompt])
                new = rng.choice([new, 0, config["total_blocks"] * bs])
            # keep feasible ones feasible for the block count
            while prompt >= 1 and new >= 1 and -(-(prompt + new) // bs) > config["total_blocks"] and kind != "rejects":
                new = max(1, new // 2)
                prompt = max(1, prompt // 2) if -(-(prompt + new) // bs) > config["total_blocks"] else prompt
            arrivals.setdefault(str(step), []).append([f"r{n}", prompt, new])
    return {"config": config, "arrivals": arrivals, "max_steps": 3000}


def reference(work):
    s = Scheduler(**work["config"])
    out, left = [], {r[0] for arrivals in work["arrivals"].values() for r in arrivals}
    for n in range(work["max_steps"]):
        events = []
        for req_id, prompt, new in work["arrivals"].get(str(n), []):
            try:
                s.add(req_id, prompt, new)
            except ValueError:
                events.append(["rejected", req_id])
                left.discard(req_id)
        plan = s.step()
        events.append({k: list(plan[k]) for k in ("decode", "prefill", "preempted", "finished")})
        left -= set(plan["finished"])
        out.append(events)
        if not left and n >= max(int(k) for k in work["arrivals"]):
            break
    return out


def first_difference(got, want):
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return f"step {i}: got {a}, expected {b}"
    return f"{len(got)} steps, {len(want)} expected"


def main():
    rng = random.Random(random.SystemRandom().randrange(2**63))  # fresh cases every verification
    kinds = ["steady", "long_prompts", "tight_kv", "tight_kv", "rejects"]
    passed = 0
    for kind in kinds:
        work = make(rng, kind)
        try:
            proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", str(TIMEOUT_S), "python3", "-I", "/tmp/driver.py"],
                                  input=json.dumps(work), capture_output=True, text=True, timeout=TIMEOUT_S + 5,
                                  cwd="/tmp", env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            try:
                got = json.loads(proc.stdout.strip().splitlines()[-1])["steps"]
                want = reference(work)
                ok = got == want
                why = "" if ok else ": " + first_difference(got, want)
            except (IndexError, ValueError, KeyError, TypeError):
                ok, why = False, f": no result (exit {proc.returncode}) {proc.stderr[-600:].strip()}"
        except subprocess.TimeoutExpired:
            ok, why = False, f": still running after {TIMEOUT_S} s"
        print(f"{'PASS' if ok else 'FAIL'} {kind}{why}"[:2000])
        passed += ok
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(kinds) else 0, "tests_passed": passed, "tests_total": len(kinds)}, f)


main()
