#!/bin/bash
set -e
cat > /app/metrics/fleet.py <<'PY'
"""Fleet-wide latency quantiles for the inference dashboard (see QUANTILES.md)."""
import math
from fractions import Fraction


def fleet_quantile(histograms, q):
    """The q-quantile of request latency across the whole fleet, in ms."""
    if not histograms:
        raise ValueError("no histograms")
    le = list(histograms[0]["le"])
    if any(list(h["le"]) != le for h in histograms):
        raise ValueError("replicas use different buckets")
    counts = [sum(h["count"][i] for h in histograms) for i in range(len(le))]
    n = counts[-1]
    if n == 0:
        return None
    rank = max(1, math.ceil(Fraction(str(q)) * n))
    for bound, c in zip(le, counts):
        if c >= rank:
            return math.inf if bound == "+Inf" else float(bound)
    return math.inf
PY
