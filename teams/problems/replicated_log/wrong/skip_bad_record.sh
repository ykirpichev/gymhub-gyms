#!/bin/bash
# Wrong: recovery no longer raises on a torn tail, but still skips a corrupt record and keeps the ones after it.
set -e
python3 - <<'PY'
p = "/app/kv/wal.py"
s = open(p).read()
s = s.replace("    while pos < len(data):", "    while pos + HEADER.size <= len(data):")
open(p, "w").write(s)
PY
