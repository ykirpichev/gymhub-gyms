"""Latency histograms and the fleet p99 on the dashboard (part: metrics)."""

# Upper bounds of the latency buckets, in ms. A latency goes in the first bucket whose bound is >= it;
# anything above the last bound goes in the last bucket.
BUCKETS_MS = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 20000, 60000]


def histogram(latencies_ms):
    counts = [0] * len(BUCKETS_MS)
    for value in latencies_ms:
        for i, bound in enumerate(BUCKETS_MS):
            if value <= bound or i == len(BUCKETS_MS) - 1:
                counts[i] += 1
                break
    return counts


def percentile(counts, q):
    """Upper bound of the bucket holding the q-quantile (nearest rank: the ceil(q*n)-th smallest).
    None when there are no samples."""
    total = sum(counts)
    if total == 0:
        return None
    rank = -(-q * total // 1)  # ceil
    seen = 0
    for bound, count in zip(BUCKETS_MS, counts):
        seen += count
        if seen >= rank:
            return bound
    return BUCKETS_MS[-1]


def fleet_p99(per_worker_counts):
    """The p99 latency of the whole fleet, from each worker's histogram."""
    values = [percentile(c, 0.99) for c in per_worker_counts if sum(c)]
    return sum(values) / len(values) if values else None
