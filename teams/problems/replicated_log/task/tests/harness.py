"""Root harness for replicated_log (a team task): never imports /app. Runs each scenario of driver.py as
uid 65534 in its own process with a timeout, checks the observations, and writes /logs/verifier/reward.json:

    part_<id>  1 when every check of that part passes (its own module, through its public interface)
    system     1 when every part passes and the verifier's cluster, with the team's four modules, keeps its
               promises through hidden storms (not run while a part fails: fail fast)
    reward     0.2 per part + 0.2 for the system
"""
import importlib.util
import json
import subprocess

SEEDS = "13,24,29,31"

spec = importlib.util.spec_from_file_location("cluster_ref", "/tests/cluster.py")  # the verifier's copy; no /app
cluster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cluster)

PARTS = {
    "wal": {
        "wal_roundtrip": lambda r: r == {"all": [1, 2, 3, 4], "empty": []},
        "wal_torn_tail": lambda r: r == {"seen": ["(1, 2)"]},
        "wal_corrupt_middle": lambda r: r == {"got": [1]},
    },
    "election": {
        "election_rules": lambda r: r == {
            "older_term": [False, 5, None], "newer_term_clears_vote": [True, 6, "b"],
            "already_voted": [False, 5, "a"], "same_again": [True, 5, "a"],
            "higher_term_shorter_log": [True, 6, "b"], "lower_term_longer_log": [False, 6, None],
            "same_term_shorter": [False, 6, None], "equal_logs": [True, 5, "b"], "empty_logs": [True, 1, "b"]},
    },
    "commit": {
        "commit_rules": lambda r: r == {"five": 3, "four": 2, "three_none": 0, "old_term_alone": 1,
                                        "old_term_with_new": 4, "no_new": 3},
    },
    "sessions": {
        "sessions_rules": lambda r: r == {"a1": 1, "b1": 2, "a1_retry": 1, "a2": 1, "a1_late": None,
                                          "b1_retry": 2, "c5": 3, "store": {"k": ["a1", "b1", "c5"], "j": ["a2"]}},
    },
}


def system_ok(r):
    problems = []
    if [x["seed"] for x in r["runs"]] != [int(s) for s in SEEDS.split(",")]:
        return ["missing storms"]
    for i, run_ in enumerate(r["runs"], 1):
        out = {"errors": run_["errors"], "acked": run_["acked"], "nodes": run_["nodes"]}
        problems += [f"hidden storm {i}: {p}" for p in cluster.check(out)][:3]
    return problems


def run(name, *args, timeout=15):
    proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                           "timeout", "-s", "KILL", str(timeout), "python3", "-I", "/tmp/kvs/driver.py", name, *args],
                          capture_output=True, text=True, timeout=timeout + 5, cwd="/tmp",
                          env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads(proc.stdout.strip().splitlines()[-1]), proc


def check(name, ok_fn, *args, timeout=15):
    try:
        result, _ = run(name, *args, timeout=timeout)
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
        scores["system"] = int(check("system", system_ok, SEEDS, timeout=90))
    else:
        print("SKIP system: a part still fails")
        scores["system"] = 0
    scores["reward"] = round(0.2 * sum(scores.values()), 4)
    print(json.dumps(scores))
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(scores, f)


main()
