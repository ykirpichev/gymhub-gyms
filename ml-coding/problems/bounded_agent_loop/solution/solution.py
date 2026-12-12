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
    trace: list[dict[str, object]] = []
    index = 0
    steps = 0
    previous = None
    streak = 0
    while True:
        if steps >= max_steps:
            return {"answer": None, "stop_reason": "step_budget", "trace": trace}
        if index >= len(script):
            return {"answer": None, "stop_reason": "model_exhausted", "trace": trace}
        response = script[index]
        index += 1
        steps += 1
        trace.append({"kind": "model", "response": response})
        if response["type"] == "final":
            return {"answer": response["answer"], "stop_reason": "final", "trace": trace}
        tool, args = response["tool"], response["args"]
        proposal = (tool, args)
        if proposal == previous:
            streak += 1
        else:
            previous = proposal
            streak = 1
        if streak >= loop_limit:
            return {"answer": None, "stop_reason": "loop_detected", "trace": trace}
        if tool not in tools:
            trace.append({
                "kind": "observation",
                "tool": tool,
                "ok": False,
                "error": f"unknown tool: {tool}",
            })
            continue
        try:
            output = tools[tool](**args)
        except Exception as exc:
            trace.append({
                "kind": "observation",
                "tool": tool,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
        else:
            trace.append({"kind": "observation", "tool": tool, "ok": True, "output": output})
