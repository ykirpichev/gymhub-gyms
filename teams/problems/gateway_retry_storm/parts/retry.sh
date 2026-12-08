#!/bin/bash
# Part "retry": RETRY_POLICY.md in order: never after output, retryable kinds, 3 attempts, backoff and Retry-After, deadline, budget.
set -e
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
