#### Approach

One loop owns all scheduling. Each pass settles skipped calls, starts ready calls in input order while slots are free, then sleeps until any tool finishes. `FIRST_COMPLETED` is what keeps one slow tool from blocking the others.

A skip can cause another skip, possibly of a call earlier in the list, so the loop makes another pass whenever something changed and there is still room.

`attempt` turns whatever the tool raises into a result, inside the timeout. A `TimeoutError` that reaches `run_one` therefore comes from the clock and never from the tool.

#### A solution

```python
import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict


class Call(TypedDict):
    id: str
    tool: str
    args: dict[str, Any]
    after: list[str]


def check(calls: list[Call], tools: dict[str, Any]) -> None:
    waiting = {call["id"]: set(call["after"]) for call in calls}
    for call in calls:
        if call["tool"] not in tools:
            raise ValueError(f"unknown tool: {call['tool']}")
        if not waiting[call["id"]] <= waiting.keys():
            raise ValueError(f"unknown dependency of {call['id']}")
    while waiting:
        free = {name for name, needs in waiting.items() if not needs & waiting.keys()}
        if not free:
            raise ValueError("the dependencies form a cycle")
        for name in free:
            del waiting[name]


async def run_calls(
    calls: list[Call],
    tools: dict[str, Callable[..., Awaitable[Any]]],
    limit: int,
    timeout: float,
) -> list[dict[str, Any]]:
    check(calls, tools)

    async def attempt(call: Call) -> dict[str, Any]:
        try:
            return {"id": call["id"], "status": "ok", "output": await tools[call["tool"]](**call["args"])}
        except Exception as e:
            return {"id": call["id"], "status": "error", "error": f"{type(e).__name__}: {e}"}

    async def run_one(call: Call) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(attempt(call), timeout)
        except asyncio.TimeoutError:  # attempt() turned the tool's own errors into results
            return {"id": call["id"], "status": "timeout"}

    results: dict[str, dict[str, Any]] = {}
    pending = list(calls)
    running: set[asyncio.Task] = set()
    try:
        while pending or running:
            waiting = []
            for call in pending:
                ended = [results[i]["status"] for i in call["after"] if i in results]
                if any(status != "ok" for status in ended):
                    results[call["id"]] = {"id": call["id"], "status": "skipped"}
                elif len(ended) == len(call["after"]) and len(running) < limit:
                    running.add(asyncio.create_task(run_one(call)))
                else:
                    waiting.append(call)
            changed = len(waiting) < len(pending)
            pending = waiting
            if running and not (changed and pending and len(running) < limit):
                done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    result = task.result()
                    results[result["id"]] = result
    finally:
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
    return [results[call["id"]] for call in calls]
```

#### Why not `gather` with a semaphore

With one task per call, each waiting for its dependencies and then for the semaphore, the order of starts is the order in which tasks reached the semaphore. A call that became ready first but stands last in the list would go first. It also needs an event per dependency and more code for skipping.

#### Pitfalls

- `except BaseException`, or a bare `except`. It swallows `CancelledError`, and the run can no longer be stopped.
- Starting the timeout when the call is queued. Calls then time out without having run.
- Cancelling without awaiting. Connections and temporary files are cleaned up at some later moment, or never.
- Detecting a cycle only when nothing can start. Other tools have run by then.

#### Follow-up answers

- **Blocking calls.** Nothing else runs meanwhile, not even the timers, so every other timeout fires late. Move the call to a thread with `asyncio.to_thread`. The thread keeps running after a timeout, so set the HTTP client's own timeout as well.
- **Retries.** Timeouts and connection errors of read-only tools. A write needs an idempotency key first, because a timeout does not say whether it happened. A validation error will fail again: return it to the model.
- **Conflicting writes.** Not the scheduler, which cannot see inside the arguments. Give the tool a lock per file, or let tools declare the resource they write and treat two such calls as dependent.
