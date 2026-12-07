#!/bin/bash
# Wrong: fixes order and the last batch, but still budgets unpadded tokens.
python3 - <<'PY'
from pathlib import Path
p = Path("/app/batcher/batching.py")
s = p.read_text()
s = s.replace("    results = []\n", "    if current:\n        batches.append(current)\n    results = [None] * len(requests)\n")
s = s.replace("            results.append(out[: len(requests[i])])", "            results[i] = out[: len(requests[i])]")
p.write_text(s)
PY
