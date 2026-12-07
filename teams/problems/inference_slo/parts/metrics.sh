#!/bin/bash
# Part "metrics": percentiles do not average; merge the histograms, then take the p99.
set -e
python3 - <<'PY'
p = "/app/serve/metrics.py"
s = open(p).read()
old = s[s.index("def fleet_p99"):]
s = s.replace(old, '''def fleet_p99(per_worker_counts):
    """The p99 latency of the whole fleet, from each worker's histogram."""
    merged = [sum(column) for column in zip(*per_worker_counts)] if per_worker_counts else []
    return percentile(merged, 0.99) if merged else None
''')
open(p, "w").write(s)
PY
