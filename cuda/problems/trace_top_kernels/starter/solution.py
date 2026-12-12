from typing import TypedDict


class TraceEvent(TypedDict, total=False):
    name: str
    cat: str
    ph: str
    ts: float
    dur: float


def solve(events: list[TraceEvent], k: int) -> list[list[float | int | str]]:
    pass
