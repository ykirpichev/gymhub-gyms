"""Fleet-wide latency quantiles for the inference dashboard.

Every replica exports a Prometheus-style latency histogram:
    {"replica": "gpu-07", "le": [5, 10, 25, ..., "+Inf"], "count": [12, 40, 97, ..., 1000]}
"""
import math


def replica_quantile(hist, q):
    total = hist["count"][-1]
    rank = q * total
    for le, c in zip(hist["le"], hist["count"]):
        if c > rank:
            return math.inf if le == "+Inf" else float(le)
    return math.inf


def fleet_quantile(histograms, q):
    """The q-quantile of request latency across the whole fleet, in ms."""
    values = [replica_quantile(h, q) for h in histograms]
    return sum(values) / len(values)
