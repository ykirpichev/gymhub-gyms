#!/bin/bash
# Wrong: counts errors and missing predictions, but still best-of-n, no normalization, no contamination check.
python3 - <<'PY'
from pathlib import Path
p = Path("/app/eval.py")
s = p.read_text()
s = s.replace("""        if not attempts:
            continue  # the model server failed on this one; not the model's fault
        scored += 1
""", "        scored += 1\n")
s = s.replace("correct / scored:.4f", "correct / scored if scored else 0:.4f")
p.write_text(s)
PY
