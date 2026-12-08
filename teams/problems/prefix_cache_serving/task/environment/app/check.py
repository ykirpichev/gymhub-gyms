"""The team's check: python3 check.py [part ...]

Runs the public cases in examples.json (each part's checks and a few whole-system runs, with their
expected results) against the code in this folder, through the same scenarios the hidden check uses
(checks.py). The hidden check runs more cases and other seeds, with its own copies of checks.py and sim/.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checks  # noqa: E402



def first_diff(got, want, path="$"):
    if isinstance(want, dict) and isinstance(got, dict):
        for key in sorted(set(got) | set(want), key=str):
            if key not in got or key not in want:
                return f"{path}.{key}: {'missing' if key not in got else 'unexpected'}"
            diff = first_diff(got[key], want[key], f"{path}.{key}")
            if diff:
                return diff
        return ""
    if isinstance(want, list) and isinstance(got, list):
        for i, (g, w) in enumerate(zip(got, want)):
            diff = first_diff(g, w, f"{path}[{i}]")
            if diff:
                return diff
        return "" if len(got) == len(want) else f"{path}: {len(got)} items, expected {len(want)}"
    return "" if got == want else f"{path}: got {json.dumps(got)[:80]}, expected {json.dumps(want)[:80]}"


def main(only):
    examples = json.loads((HERE / "examples.json").read_text())
    failed = set()
    for case in examples:
        if only and case["part"] not in only:
            continue
        try:
            got = json.loads(json.dumps(getattr(checks, "scenario_" + case["check"])(checks.Loader(), *case["args"])))
            why = first_diff(got, case["expected"])
            judge = getattr(checks, "judge_" + case["check"], None)
            if not why and judge:
                why = "; ".join(judge(got, *case["args"]))
        except Exception as exc:  # noqa: BLE001
            why = f"raised {type(exc).__name__}: {exc}"
        if why:
            failed.add(case["part"])
        print(f"{'PASS' if not why else 'FAIL'} [{case['part']}] {case['check']}{': ' + why if why else ''}")
    parts = sorted({c["part"] for c in examples if not only or c["part"] in only})
    print()
    for part in parts:
        print(f"  {part:12s} {'ok' if part not in failed else 'FAILING'}")
    print("\nAll public checks pass." if not failed else f"\n{len(failed)} of {len(parts)} failing.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))
