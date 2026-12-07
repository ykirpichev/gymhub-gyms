"""Runs as uid 65534: the only process that imports the participant's code. argv[1] is "check" (JSON
cases in, {"kept", "stats"} out, one line each) or "time" (one JSON list of lines in, seconds out)."""
import json
import sys
import time

sys.path.insert(0, "/app")
from textkit.dedupe import dedupe  # noqa: E402

if sys.argv[1] == "check":
    for line in sys.stdin:
        lines = json.loads(line)
        stats = {}
        kept = dedupe(list(lines), stats)
        print(json.dumps({"kept": kept, "stats": stats, "plain": dedupe(list(lines))}), flush=True)
else:
    lines = json.loads(sys.stdin.read())
    start = time.perf_counter()
    kept = dedupe(lines)
    print(json.dumps({"seconds": time.perf_counter() - start, "kept": len(kept)}), flush=True)
