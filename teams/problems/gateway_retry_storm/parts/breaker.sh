#!/bin/bash
# Part "breaker": consecutive failures open it, one probe at a time when half open, doubled cooldown up to max, late answers ignored.
set -e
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
