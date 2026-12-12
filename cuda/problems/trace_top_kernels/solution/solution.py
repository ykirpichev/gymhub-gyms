from typing import TypedDict


class TraceEvent(TypedDict, total=False):
    name: str
    cat: str
    ph: str
    ts: float
    dur: float


def solve(events: list[TraceEvent], k: int) -> list[list[float | int | str]]:
    totals = {}
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        count, total = totals.get(event["name"], (0, 0.0))
        totals[event["name"]] = (count + 1, total + event.get("dur", 0.0))
    ranked = sorted(totals.items(), key=lambda item: (-item[1][1], item[0]))
    return [[name, count, total] for name, (count, total) in ranked[:k]]
