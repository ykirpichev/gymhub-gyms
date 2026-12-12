from typing import TypedDict


class Request(TypedDict):
    id: int
    arrival: float
    prompt: int
    prefilled: int
    generated: int
    to_prefill: int


class Prefill(TypedDict):
    prefill: dict[int, int]


class Plan(Prefill, total=False):
    preempt: list[int]


class Scheduler:
    BUDGET = 1024      # prefill tokens per step
    RESERVE = 0.15     # share of the KV cache kept free for decode growth

    def plan(
        self,
        now: float,
        waiting: list[Request],
        running: list[Request],
        kv_used: int,
        kv_capacity: int,
    ) -> Plan:
        prefill, budget, pending = {}, self.BUDGET, 0
        for r in running:
            left = r["to_prefill"]
            if left > 0:
                pending += left
                if budget > 0:
                    n = min(budget, left)
                    prefill[r["id"]] = n
                    budget -= n
        free = kv_capacity * (1 - self.RESERVE) - kv_used - pending
        for r in waiting:
            if budget <= 0:
                break
            total = r["to_prefill"]
            if total > free:
                break
            n = min(budget, total)
            prefill[r["id"]] = n
            budget -= n
            free -= total
        return {"prefill": prefill}
