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
    def plan(
        self,
        now: float,
        waiting: list[Request],
        running: list[Request],
        kv_used: int,
        kv_capacity: int,
    ) -> Plan:
        prefill, free = {}, kv_capacity - kv_used
        for r in waiting:
            if r["to_prefill"] > free:
                break
            prefill[r["id"]] = r["to_prefill"]
            free -= r["to_prefill"]
        return {"prefill": prefill}
