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
