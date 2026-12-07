#!/bin/bash
# Wrong: restores the original order but keeps the dropped last batch and the unpadded budget.
python3 - <<'PY'
from pathlib import Path
p = Path("/app/batcher/batching.py")
s = p.read_text()
s = s.replace("    results = []\n", "    results = [None] * len(requests)\n")
s = s.replace("            results.append(out[: len(requests[i])])", "            results[i] = out[: len(requests[i])]")
p.write_text(s)
PY
