#### Approach

The log is the state. Nothing that matters lives only in memory, so resuming is reading the log and entering the same loop at the right place. The last event decides:

| Last event | Next action |
|---|---|
| none, or `result` | ask the model |
| `model`, final | return the answer |
| `model`, tool | the tool cannot have run: start it |
| `started` | the tool may have run: idempotent or not decides |

`started` makes the difference between the last two rows. Without it, a crash before the tool and a crash after it leave the same log.

#### A solution

```python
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
```

#### Pitfalls

- Saving the model's response after the tool ran. A crash in between loses the response, and the model may ask for something else next time.
- Rerunning every open call because "it probably did not get that far".
- Catching `BaseException`. A shutdown signal is then recorded as a tool error and the run carries on.
- Using a random key per attempt. The key must be the same on the retry, so derive it from the position in the log.

#### Follow-up answers

- **Exactly once.** Not in general. The effect and the log are in two systems, and a crash can always fall between them. You choose at-least-once or at-most-once, and idempotency at the receiver turns at-least-once into one effect. The alternative is to query the service for the outcome before retrying.
- **New prompt.** Pin each run to the version it started with, and store that version in the first event. Resuming old history under a new prompt produces responses neither version was tested with. Migrate only runs you can restart cheaply.
