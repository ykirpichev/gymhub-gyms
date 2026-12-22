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
    """Start or resume a run and return the final answer."""
    raise NotImplementedError
