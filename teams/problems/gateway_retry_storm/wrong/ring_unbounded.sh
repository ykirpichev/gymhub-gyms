#!/bin/bash
# Wrong: every part right except ring, which ignores the load bound (plain consistent hashing).
set -e
cat > /app/gw/ring.py <<'PY'
"""Routing (part: ring): consistent hashing with bounded loads, so requests that share a prompt prefix go
to the replica that already has it cached, without letting one replica drown.

point(text) -> int
    64-bit FNV-1a of text.encode("utf-8"): h = 0xcbf29ce484222325; for each byte:
    h = ((h ^ byte) * 0x100000001b3) mod 2**64.
Ring(replicas, vnodes)
    Each replica r gets vnodes points on the ring: point(f"{r}#{i}") for i in range(vnodes). Points are
    sorted by (value, replica name).
pick(key, loads, up, c_num, c_den) -> str | None
    loads: {replica: requests in flight}; up: the replicas that may take traffic (others are skipped).
    The bound: cap = ceil(c * (total + 1) / n_up) with c = c_num / c_den, total = the in-flight load of the
    up replicas, n_up = how many are up. Start at the first ring point with value >= point(key) (wrapping
    around to the start), walk clockwise, and return the first replica that is up and has load < cap. None
    when no replica is up.
"""

_MASK = (1 << 64) - 1


def point(text):
    h = 0xCBF29CE484222325
    for byte in str(text).encode("utf-8"):
        h = ((h ^ byte) * 0x100000001B3) & _MASK
    return h


class Ring:
    def __init__(self, replicas, vnodes):
        self.points = sorted((point(f"{r}#{i}"), r) for r in replicas for i in range(vnodes))

    def pick(self, key, loads, up, c_num, c_den):
        up = set(up)
        live = [r for _p, r in self.points if r in up]
        if not live:
            return None
        n_up = len(set(live))
        total = sum(loads.get(r, 0) for r in set(live))
        cap = -(-(c_num * (total + 1)) // (c_den * n_up))
        h = point(key)
        start = 0
        while start < len(self.points) and self.points[start][0] < h:
            start += 1
        for i in range(len(self.points)):
            _p, r = self.points[(start + i) % len(self.points)]
            if r in up:
                return r
        return None
PY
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
cat > /app/gw/breaker.py <<'PY'
"""Circuit breaker (part: breaker): stop sending traffic to a replica that keeps failing, and probe it
carefully before trusting it again. One Breaker per replica.

Breaker(threshold, cooldown, max_cooldown)
    States: "closed" (traffic flows), "open" (none), "half_open" (exactly one probe at a time).
allow(now) -> "yes" | "probe" | "no"
    closed: "yes". open: once now >= the time it opened + its current cooldown, it becomes half_open
    (and falls through); before that, "no". half_open: "probe" if no probe is in flight (the request
    becomes the probe), else "no".
record(ok, now, probe)
    The outcome of a request this breaker allowed; probe says whether allow() called it the probe.
    A probe's outcome (only while half_open): success closes the breaker (failures reset, cooldown back to
    the base); failure opens it again at now with the cooldown doubled, at most max_cooldown.
    Any other outcome counts only while closed: a success resets the run of consecutive failures, a
    failure adds one, and at `threshold` consecutive failures the breaker opens (opened at now, cooldown =
    the base cooldown). While open or half_open, non-probe outcomes are ignored (late answers).
state(now) -> str
    "closed", "open" or "half_open", after the open -> half_open move that allow(now) would make (but
    without taking the probe).
"""


class Breaker:
    def __init__(self, threshold, cooldown, max_cooldown):
        self.threshold, self.base, self.max = threshold, cooldown, max_cooldown
        self.mode, self.fails, self.opened, self.cooldown, self.probing = "closed", 0, 0, cooldown, False

    def _tick(self, now):
        if self.mode == "open" and now >= self.opened + self.cooldown:
            self.mode, self.probing = "half_open", False

    def allow(self, now):
        self._tick(now)
        if self.mode == "closed":
            return "yes"
        if self.mode == "half_open" and not self.probing:
            self.probing = True
            return "probe"
        return "no"

    def record(self, ok, now, probe):
        if probe:
            if self.mode != "half_open":
                return
            self.probing = False
            if ok:
                self.mode, self.fails, self.cooldown = "closed", 0, self.base
            else:
                self.mode, self.opened, self.cooldown = "open", now, min(self.max, self.cooldown * 2)
        elif self.mode == "closed":
            self.fails = 0 if ok else self.fails + 1
            if self.fails >= self.threshold:
                self.mode, self.opened, self.cooldown = "open", now, self.base

    def state(self, now):
        self._tick(now)
        return self.mode
PY
cat > /app/gw/retry.py <<'PY'
"""Retries (part: retry): whether and when to retry a failed request. RETRY_POLICY.md is the contract;
read it closely, the order of the rules matters.

Budget(capacity, per_request, retry_cost): deposit(), spend(cost) -> bool, level() -> int
decide(request, error, now, budget) -> {"retry": False} | {"retry": True, "at": int, "paid": bool}
"""

RETRYABLE = {"unavailable", "overloaded", "timeout"}


class Budget:
    def __init__(self, capacity, per_request, retry_cost):
        self.capacity, self.per_request, self.retry_cost = capacity, per_request, retry_cost
        self.tokens = capacity

    def deposit(self):
        self.tokens = min(self.capacity, self.tokens + self.per_request)

    def spend(self, cost):
        if self.tokens < cost:
            return False
        self.tokens -= cost
        return True

    def level(self):
        return self.tokens


def decide(request, error, now, budget):
    no = {"retry": False}
    if request.get("streamed", 0) > 0:
        return no
    kind = error.get("kind")
    if not (kind in RETRYABLE or (kind == "internal" and request.get("idempotent"))):
        return no
    if request["attempts"] >= 3:
        return no
    wait = 2 * 2 ** (request["attempts"] - 1)
    if error.get("retry_after") is not None:
        wait = max(wait, error["retry_after"])
    if now + wait >= request["deadline"]:
        return no
    if request["tier"] == "interactive" and request.get("free_retries_used", 0) == 0:
        return {"retry": True, "at": now + wait, "paid": False}
    if not budget.spend(budget.retry_cost):
        return no
    return {"retry": True, "at": now + wait, "paid": True}
PY
