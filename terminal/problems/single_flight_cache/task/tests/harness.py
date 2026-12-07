"""Root harness for single-flight-cache: never imports /app. Runs each scenario of driver.py as uid 65534
in its own process with a timeout (a deadlock fails only that scenario), checks the observations and
writes /logs/verifier/reward.json."""
import json
import subprocess

CHECKS = {
    "stampede": lambda r: r["calls"] == 1 and r["ok"] == 32 and r["same_object"],
    "parallel_keys": lambda r: r["ok"] == 8 and r["right"] and r["elapsed"] < 1.3,
    "hit_during_load": lambda r: r["right"] and r["elapsed"] < 0.2,
    "failure": lambda r: r["first"] == {"errors": 8, "value_errors": 8, "calls": 1} and r["retry"] == {"ok": True, "calls": 2},
    "many_keys": lambda r: r["calls"] and r["right"],
    "none_value": lambda r: r["calls"] == 1 and r["right"],
    "nested": lambda r: r["right"] and r["base_calls"] == 1,
}
TIMEOUT_S = 15


def main():
    passed = 0
    for name, ok_fn in CHECKS.items():
        try:
            proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", str(TIMEOUT_S),
                                   "python3", "-I", "/tmp/driver.py", name], capture_output=True, text=True,
                                  timeout=TIMEOUT_S + 5, cwd="/tmp",
                                  env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            try:
                result = json.loads(proc.stdout.strip().splitlines()[-1])
                ok = bool(ok_fn(result))
                why = "" if ok else f": {result}"
            except (IndexError, ValueError, KeyError, TypeError):
                ok, why = False, f": no result (exit {proc.returncode}) {proc.stderr[-600:].strip()}"
        except subprocess.TimeoutExpired:
            ok, why = False, f": still running after {TIMEOUT_S} s (deadlock?)"
        print(f"{'PASS' if ok else 'FAIL'} {name}{why}")
        passed += ok
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(CHECKS) else 0, "tests_passed": passed, "tests_total": len(CHECKS)}, f)


main()
