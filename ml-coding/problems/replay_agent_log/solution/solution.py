from collections.abc import Callable
from typing import Any, TypedDict


Event = dict[str, Any]


class Tool(TypedDict):
    fn: Callable[..., Any]
    idempotent: bool


def run_agent(
    log: list[Event],
    append: Callable[[Event], None],
    model: Callable[[list[Event]], dict[str, Any]],
    tools: dict[str, Tool],
) -> object:
    history = [event for event in log if event["kind"] != "started"]
    interrupted = bool(log) and log[-1]["kind"] == "started"

    def save(event: Event) -> None:
        append(event)
        if event["kind"] != "started":
            history.append(event)

    while True:
        if not history or history[-1]["kind"] == "result":
            n = history[-1]["n"] + 1 if history else 0
            save({"kind": "model", "n": n, "response": model(list(history))})

        n, response = history[-1]["n"], history[-1]["response"]
        if response["type"] == "final":
            return response["answer"]

        tool = tools[response["tool"]]
        if interrupted and not tool["idempotent"]:
            result = {"ok": False, "error": "unknown outcome: interrupted"}
        else:
            save({"kind": "started", "n": n})
            try:
                result = {"ok": True, "output": tool["fn"](f"call-{n}", **response["args"])}
            except Exception as e:
                result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        interrupted = False
        save({"kind": "result", "n": n, **result})
