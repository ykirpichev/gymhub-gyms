#!/bin/bash
set -euo pipefail
cd /app
first_good=$(git log --format=%H --diff-filter=A -- bench.py | tail -1)
cat > /tmp/is_fast.sh <<'SH'
#!/bin/bash
# good (0) when dedupe is linear: doubling the input at most ~3x the time; skip (125) when it cannot run.
t() { timeout 60 python3 -c "
import random, sys, time
sys.path.insert(0, '.')
try:
    from textkit.dedupe import dedupe
except Exception:
    sys.exit(125)
rng = random.Random(0)
lines = ['line %d %d' % (rng.randrange(10**9), i) for i in range($1)]
t = time.perf_counter(); dedupe(lines + lines); print(time.perf_counter() - t)
"; }
a=$(t 4000) || exit 125
b=$(t 16000) || exit 125
python3 -c "import sys; sys.exit(0 if $b < 8 * $a + 0.02 else 1)"
SH
chmod +x /tmp/is_fast.sh
git bisect start HEAD "$first_good" >/dev/null
git bisect run /tmp/is_fast.sh > /tmp/bisect.log 2>&1
bad=$(git rev-parse refs/bisect/bad)
git bisect reset >/dev/null 2>&1
echo "$bad" > /app/BAD_COMMIT
python3 - <<'PY'
from pathlib import Path
p = Path("/app/textkit/dedupe.py")
s = p.read_text()
s = s.replace("    kept = []  # keys in first-seen order\n", "    kept = set()  # keys seen so far\n")
s = s.replace("        kept.append(key)\n", "        kept.add(key)\n")
p.write_text(s)
PY
git -c user.name=oracle -c user.email=oracle@example.com commit -qam "dedupe: a set for seen keys (linear again)"
