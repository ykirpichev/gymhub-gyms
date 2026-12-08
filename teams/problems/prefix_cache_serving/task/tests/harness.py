"""Root harness for a GymHub team task (RFC 002). It never imports /app.

Every check is a scenario in checks.py (the same file the team has as /app/checks.py). Each scenario runs
twice: as uid 65534 against the team's code (driver.py, the only process that imports /app), and here, as
root, against the verifier's reference (ref/). A check passes when the two observations are equal and the
scenario's own judge, if it has one, finds nothing wrong. The arguments (hidden cases and seeds) are in
cases.json. Writes /logs/verifier/reward.json:

    part_<id>  1 when every check of that part passes (its own module, through its contract)
    system     1 when every part passes and every whole-system run matches (skipped while a part fails)
    reward     the weighted sum (checks.PART_WEIGHTS, checks.SYSTEM_WEIGHT)
"""
import json
import subprocess
import sys

sys.path.insert(0, "/tests")
sys.path.insert(1, "/tests/ref")
import checks  # noqa: E402

CASES = json.load(open("/tests/cases.json"))


def first_diff(got, want, path="$"):
    if type(got) is not type(want):
        return f"{path}: got {_short(got)}, expected {_short(want)}"
    if isinstance(want, dict):
        for key in sorted(set(got) | set(want), key=str):
            if key not in got:
                return f"{path}.{key}: missing"
            if key not in want:
                return f"{path}.{key}: unexpected"
            diff = first_diff(got[key], want[key], f"{path}.{key}")
            if diff:
                return diff
        return ""
    if isinstance(want, list):
        for i, (g, w) in enumerate(zip(got, want)):
            diff = first_diff(g, w, f"{path}[{i}]")
            if diff:
                return diff
        return "" if len(got) == len(want) else f"{path}: {len(got)} items, expected {len(want)}"
    return "" if got == want else f"{path}: got {_short(got)}, expected {_short(want)}"


def _short(value):
    text = json.dumps(value)
    return text if len(text) <= 80 else text[:77] + "..."


def expected(name, args):
    try:
        value = getattr(checks, "scenario_" + name)(checks.Loader(), *args)
        return {"ok": True, "value": json.loads(json.dumps(value))}
    except Exception as exc:  # noqa: BLE001  (the reference raising is a bug in the task, shown in the log)
        return {"ok": False, "error": f"reference raised {type(exc).__name__}: {exc}"}


def observe(name, args, timeout):
    proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                           "timeout", "-s", "KILL", str(timeout), "python3", "-I", "/tmp/verifier/driver.py",
                           name, json.dumps(args)],
                          capture_output=True, text=True, timeout=timeout + 5, cwd="/tmp",
                          env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    lines = proc.stdout.strip().splitlines()
    if not lines:
        tail = proc.stderr.strip().splitlines()[-1:] or [f"exit {proc.returncode}"]
        return {"ok": False, "error": f"no result ({tail[0][:200]})"}
    return json.loads(lines[-1])


def check(name, args, timeout):
    label = f"{name}{json.dumps(args)}" if len(json.dumps(args)) < 40 else name
    try:
        got = observe(name, args, timeout)
    except subprocess.TimeoutExpired:
        got = {"ok": False, "error": f"still running after {timeout} s"}
    except (ValueError, KeyError, TypeError) as exc:
        got = {"ok": False, "error": f"no usable result ({type(exc).__name__})"}
    want = expected(name, args)
    if not want["ok"]:
        why = want["error"]
    elif not isinstance(got, dict) or not got.get("ok"):
        why = str((got or {}).get("error") or "failed")[:300]
    else:
        why = first_diff(got.get("value"), want["value"])
        judge = getattr(checks, "judge_" + name, None)
        if not why and judge:
            why = "; ".join(judge(got.get("value"), *args))
    print(f"{'PASS' if not why else 'FAIL'} {label}{': ' + why if why else ''}", flush=True)
    return not why


def main():
    scores = {}
    for part in checks.PART_WEIGHTS:
        results = [check(c["check"], c["args"], c.get("timeout", 20)) for c in CASES["parts"][part]]
        scores[f"part_{part}"] = int(all(results))
    if all(scores.values()):
        scores["system"] = int(all([check(c["check"], c["args"], c.get("timeout", 90)) for c in CASES["system"]]))
    else:
        print("SKIP system: a part still fails")
        scores["system"] = 0
    weights = {f"part_{p}": w for p, w in checks.PART_WEIGHTS.items()} | {"system": checks.SYSTEM_WEIGHT}
    scores["reward"] = round(sum(weights[k] * v for k, v in scores.items()), 4)
    print(json.dumps(scores))
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(scores, f)


main()
