#### The idea
Separate the two phases, as a compiler does:

1. **Validate the whole plan** before any side effect: size limit, unique ids, and every `$id.output` reference pointing
   at an **earlier** step. With references only allowed backwards, the plan is a DAG in topological order already, and
   cycles are impossible.
2. **Execute in order**, keeping each step's status and output. A step whose references are not all `"ok"` is skipped
   with the list of blockers; independent steps still run.

The plan from the statement, as a dependency graph:

```mermaid
flowchart LR
    s1["s1 fetch a.com: ok"] --> s2["s2 words: ok"]
    s2 --> s5["s5 count: ok"]
    s3["s3 fetch c.com: error"] --> s4["s4 count: skipped"]
    s4 --> s6["s6 add: skipped"]
    s5 --> s6
```

References are found by a recursive walk over strings, lists and dicts, and matched with `fullmatch` so a reference
inside a longer string stays a literal.

#### A solution
```python
import re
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


REF = re.compile(r"\$([A-Za-z0-9_]+)\.output")


def refs(value: object) -> list[str]:
    """Ids referenced anywhere inside value, in order of appearance."""
    if isinstance(value, str):
        match = REF.fullmatch(value)
        return [match.group(1)] if match else []
    if isinstance(value, dict):
        return [r for v in value.values() for r in refs(v)]
    if isinstance(value, list):
        return [r for v in value for r in refs(v)]
    return []


def resolve(value: object, outputs: dict[str, object]) -> object:
    if isinstance(value, str):
        match = REF.fullmatch(value)
        return outputs[match.group(1)] if match else value
    if isinstance(value, dict):
        return {k: resolve(v, outputs) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, outputs) for v in value]
    return value


def solve(
    plan: list[Step],
    tools: dict[str, Callable[..., object]],
    max_steps: int,
) -> list[TraceEntry]:
    if len(plan) > max_steps:
        raise ValueError(f"plan has {len(plan)} steps, the limit is {max_steps}")
    seen = set()
    for step in plan:
        if step["id"] in seen:
            raise ValueError(f"duplicate step id {step['id']!r}")
        missing = [r for r in refs(step["args"]) if r not in seen]
        if missing:
            raise ValueError(f"step {step['id']!r} references {missing[0]!r}, which is not an earlier step")
        seen.add(step["id"])

    trace: list[TraceEntry] = []
    status: dict[str, str] = {}
    outputs: dict[str, object] = {}
    for step in plan:
        entry: TraceEntry = {"id": step["id"], "tool": step["tool"], "status": "error"}
        blocked = sorted({r for r in refs(step["args"]) if status[r] != "ok"})
        if blocked:
            entry["status"], entry["blocked_by"] = "skipped", blocked
        elif step["tool"] not in tools:
            entry["status"], entry["error"] = "error", f"unknown tool: {step['tool']}"
        else:
            try:
                args = {k: resolve(v, outputs) for k, v in step["args"].items()}
                output = tools[step["tool"]](**args)
                entry["status"], entry["output"] = "ok", output
                outputs[step["id"]] = output
            except Exception as exc:
                entry["status"], entry["error"] = "error", f"{type(exc).__name__}: {exc}"
        status[step["id"]] = entry["status"]
        trace.append(entry)
    return trace
```

#### What it costs
`O(size of the plan's arguments)` for validation and resolution, plus the tool calls. Steps without a dependency path
between them could run in parallel; a scheduler would run every step whose references are all done, which is how
LLMCompiler-style executors cut latency.

#### Pitfalls
- Validating lazily, step by step, so the first few tools run before a bad reference is found.
- `re.search` instead of `re.fullmatch`, which treats `"total: $a.output"` as a reference.
- Skipping every step after a failure instead of only the ones that depend on it.
- Calling the tool for a skipped step (the tests record calls).

#### Follow-up answers

- **How would you run independent steps in parallel?** Start every step whose dependencies are finished, up to a limit. When a step ends, reduce the waiting count of its dependents and start those that reach zero.
- **A step fails halfway through. When should the agent re-plan, and when stop?** Retry transient errors first. Re-plan if the failure is information the planner can use, such as a missing file, and pass on the results so far. Stop when a side effect may have happened, or when the re-plan budget is used up.
- **How do you stop a plan from calling a dangerous tool?** Enforce it in the executor, not in the prompt: an allowlist per run, checked arguments, approval for tools with side effects, and credentials limited to what the task needs.
