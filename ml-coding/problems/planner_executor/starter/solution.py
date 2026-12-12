from typing import Callable, Literal, TypedDict


class Step(TypedDict):
    id: str
    tool: str
    args: dict[str, object]


class StepStatus(TypedDict):
    id: str
    tool: str
    status: Literal["ok", "error", "skipped"]


class TraceEntry(StepStatus, total=False):
    output: object
    error: str
    blocked_by: list[str]


def solve(
    plan: list[Step],
    tools: dict[str, Callable[..., object]],
    max_steps: int,
) -> list[TraceEntry]:
    """Validate the plan (ValueError if invalid), run its steps in order, and return the trace list."""
    raise NotImplementedError
