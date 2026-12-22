#### The idea
An agent loop needs guardrails, because a model can repeat itself forever. Check the stop conditions at the top of each
iteration in a fixed order, then handle the response:

```mermaid
flowchart TD
    A["iteration"] --> B{"steps ≥ max_steps?"}
    B -- yes --> S1["step_budget"]
    B -- no --> C{"script empty?"}
    C -- yes --> S2["model_exhausted"]
    C -- no --> D["consume response, trace it"]
    D --> E{"final?"}
    E -- yes --> S3["final + answer"]
    E -- no --> F{"same call N times in a row?"}
    F -- yes --> S4["loop_detected (no call)"]
    F -- no --> G["call tool or record unknown tool"]
    G --> A
```

Loop detection is a streak counter: compare `(tool, args)` with the previous proposal; equal increments the streak,
different resets it to 1.

#### A solution
```python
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
```

#### What it costs
`O(max_steps)` iterations plus the tool calls. Real loops add a wall-clock budget and a token budget, feed each
observation back to the model, and treat a tool error as information (the model can correct itself) rather than a
reason to stop.

#### Pitfalls
- Checking the step budget after consuming a response, which lets one extra response through.
- Calling the tool on the proposal that trips the loop detector.
- Resetting the streak on an unknown tool.
- Letting a tool exception escape the loop.
- Comparing args with `is` or by JSON string, so key order matters.

#### Follow-up answers

- **How would you budget by tokens or wall time instead of steps?** Keep a running total and check it before each model call, reserving room for the longest reply you allow. Wall time also needs a timeout on every tool, because a check between steps cannot stop a call that hangs.
- **The model calls the same tool with slightly different arguments forever. How do you detect it?** Exact comparison misses it. Count calls per tool, or compare the results: several calls in a row that return nothing new mean no progress. Report that to the model once, then stop.
- **What would you log so a failed run can be replayed and debugged?** Every model response, every tool call with its arguments, result, error and duration, and the versions of the model, prompt and tools. Replaying the recorded responses then reproduces the run without the model.
