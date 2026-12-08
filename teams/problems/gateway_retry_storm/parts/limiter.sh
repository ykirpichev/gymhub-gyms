#!/bin/bash
# Part "limiter": lazy integer refill capped at capacity, never backwards, -1 above capacity, ceil wait.
set -e
cat > /app/gw/limiter.py <<'PY'
"""Rate limits (part: limiter): a token bucket per tenant, counted in tokens of text (prompt plus the
most it may generate), in exact integer arithmetic.

Limiter(limits)
    limits: {tenant: {"capacity": int, "per_tick": int}}. Each bucket starts full at tick 0.
take(tenant, cost, now) -> int
    First refill: the bucket gains per_tick for every tick since its last refill, up to capacity (ticks
    never go backwards for a bucket; an older `now` refills nothing). Then:
      - cost > capacity: -1 (it can never fit; nothing is taken);
      - cost <= the bucket: take it, return 0;
      - otherwise: take nothing and return the number of whole ticks until the bucket would hold cost:
        ceil((cost - bucket) / per_tick).
    A tenant with no limits entry is never limited: 0.
level(tenant, now) -> int
    The bucket after refilling to `now` (no limit: -1).
"""


class Limiter:
    def __init__(self, limits):
        self.limits = {t: dict(v) for t, v in limits.items()}
        self.state = {t: [v["capacity"], 0] for t, v in self.limits.items()}

    def _refill(self, tenant, now):
        level, last = self.state[tenant]
        if now > last:
            lim = self.limits[tenant]
            level = min(lim["capacity"], level + (now - last) * lim["per_tick"])
            last = now
        self.state[tenant] = [level, last]
        return level

    def take(self, tenant, cost, now):
        if tenant not in self.limits:
            return 0
        level = self._refill(tenant, now)
        lim = self.limits[tenant]
        if cost > lim["capacity"]:
            return -1
        if cost <= level:
            self.state[tenant][0] = level - cost
            return 0
        return -(-(cost - level) // lim["per_tick"])

    def level(self, tenant, now):
        if tenant not in self.limits:
            return -1
        return self._refill(tenant, now)
PY
