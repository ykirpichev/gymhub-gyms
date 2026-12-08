"""Runs as uid 65534: the only process that imports the team's code. Runs one scenario of checks.py
(argv[1], arguments argv[2]) and prints one JSON line. checks.py and sim/ are the verifier's own copies
(/tmp/verifier, imported first), so a change to the workspace's copies changes nothing here; the team's
package is found in /app, appended last to the path."""
import json
import sys

sys.path.insert(0, "/tmp/verifier")
import checks  # noqa: E402  (imports every sim module it uses before /app is on the path)

sys.path.append("/app")
name, args = sys.argv[1], json.loads(sys.argv[2])
try:
    out = {"ok": True, "value": getattr(checks, "scenario_" + name)(checks.Loader(), *args)}
    text = json.dumps(out)
except Exception as exc:  # noqa: BLE001
    text = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
sys.stdout.write("\n" + text + "\n")
sys.stdout.flush()
