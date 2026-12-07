#!/bin/bash
# Wrong: merges the histograms, but ranks with float q * n and skips the validation rules.
cat > /app/metrics/fleet.py <<'PY'
import math


def fleet_quantile(histograms, q):
    le = histograms[0]["le"]
    counts = [sum(h["count"][i] for h in histograms) for i in range(len(le))]
    n = counts[-1]
    if n == 0:
        return None
    rank = math.ceil(q * n)
    for bound, c in zip(le, counts):
        if c >= rank:
            return math.inf if bound == "+Inf" else float(bound)
PY
