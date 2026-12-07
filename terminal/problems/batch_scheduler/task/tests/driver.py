"""Runs as uid 65534: the only process that imports the participant's code. Reads one workload (JSON on
stdin, made by harness.py), feeds the arrivals to Scheduler.add and calls step() until everything has
finished (or a step limit), and prints one JSON line: every step's plan."""
import json
import sys

sys.path.insert(0, "/app")
from serving import Scheduler  # noqa: E402

work = json.loads(sys.stdin.read())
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
    events.append({k: list(plan.get(k, [])) for k in ("decode", "prefill", "preempted", "finished")})
    left -= set(plan.get("finished", []))
    out.append(events)
    if not left and n >= max(int(k) for k in work["arrivals"]):
        break
print(json.dumps({"steps": out}), flush=True)
