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
