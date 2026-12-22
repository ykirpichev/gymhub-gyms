import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict


class Call(TypedDict):
    id: str
    tool: str
    args: dict[str, Any]
    after: list[str]


async def run_calls(
    calls: list[Call],
    tools: dict[str, Callable[..., Awaitable[Any]]],
    limit: int,
    timeout: float,
) -> list[dict[str, Any]]:
    """Run every call, respecting dependencies, the limit and the timeout. Results follow input order."""
    raise NotImplementedError
