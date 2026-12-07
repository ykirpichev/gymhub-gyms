#!/bin/bash
# Wrong: the dashboard takes the worst worker's p99 instead of the fleet's (too pessimistic, still not the real p99).
set -e
python3 - <<'PY'
p = "/app/serve/metrics.py"
s = open(p).read()
s = s.replace("return sum(values) / len(values) if values else None", "return max(values) if values else None")
open(p, "w").write(s)
PY
