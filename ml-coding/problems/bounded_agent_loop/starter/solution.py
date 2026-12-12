from typing import Callable, Literal, TypedDict


class ToolCall(TypedDict):
    type: Literal["tool"]
    tool: str
    args: dict[str, object]


class FinalAnswer(TypedDict):
    type: Literal["final"]
    answer: object


class LoopResult(TypedDict):
    answer: object
    stop_reason: Literal["final", "step_budget", "loop_detected", "model_exhausted"]
    trace: list[dict[str, object]]


def solve(
    script: list[ToolCall | FinalAnswer],
    tools: dict[str, Callable[..., object]],
    max_steps: int,
    loop_limit: int,
) -> LoopResult:
    """Run the scripted model until a final answer, the step budget, or a repeated tool call."""
    raise NotImplementedError
