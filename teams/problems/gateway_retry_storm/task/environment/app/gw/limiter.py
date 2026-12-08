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
        self.limits = limits
        self.level_ = {t: v["capacity"] for t, v in limits.items()}
        self.last = {t: 0 for t in limits}

    def take(self, tenant, cost, now):
        if tenant not in self.limits:
            return 0
        lim = self.limits[tenant]
        self.level_[tenant] += (now - self.last[tenant]) * lim["per_tick"]
        self.last[tenant] = now
        if cost <= self.level_[tenant]:
            self.level_[tenant] -= cost
            return 0
        if cost > self.level_[tenant] + lim["per_tick"] * 10:
            return -1
        return (cost - self.level_[tenant]) // lim["per_tick"]

    def level(self, tenant, now):
        if tenant not in self.limits:
            return -1
        return self.level_[tenant] + (now - self.last[tenant]) * self.limits[tenant]["per_tick"]
