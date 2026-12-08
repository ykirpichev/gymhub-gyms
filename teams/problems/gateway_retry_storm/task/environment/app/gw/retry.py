"""Retries (part: retry): whether and when to retry a failed request. RETRY_POLICY.md is the contract;
read it closely, the order of the rules matters.

Budget(capacity, per_request, retry_cost): deposit(), spend(cost) -> bool, level() -> int
decide(request, error, now, budget) -> {"retry": False} | {"retry": True, "at": int, "paid": bool}
"""


class Budget:
    def __init__(self, capacity, per_request, retry_cost):
        self.capacity, self.per_request, self.retry_cost = capacity, per_request, retry_cost
        self.tokens = capacity

    def deposit(self):
        self.tokens += self.per_request

    def spend(self, cost):
        self.tokens -= cost
        return True

    def level(self):
        return self.tokens


def decide(request, error, now, budget):
    if error.get("kind") == "bad_request" or request["attempts"] > 3:
        return {"retry": False}
    wait = error.get("retry_after") or 2 ** request["attempts"]
    budget.spend(budget.retry_cost)
    return {"retry": True, "at": now + wait, "paid": True}
