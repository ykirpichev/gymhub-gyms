from typing import Callable, Literal, TypedDict


ToolType = Literal["string", "integer", "number", "boolean", "array", "object"]


class Status(TypedDict):
    ok: bool


class ToolResult(Status, total=False):
    result: object
    error: str
    details: list[str]
    message: str


class ToolRegistry:
    """Registry of callable tools with argument validation and an approval gate for side effects."""

    def __init__(self) -> None:
        raise NotImplementedError

    def register(
        self,
        name: str,
        fn: Callable[..., object],
        schema: dict[str, ToolType],
        side_effect: bool = False,
    ) -> None:
        """Add a tool; raise ValueError for a duplicate name or a schema that does not match fn."""
        raise NotImplementedError

    def call(self, name: str, args: dict[str, object], approved: bool = False) -> ToolResult:
        """Validate, check approval, run the tool, and return a structured result dict."""
        raise NotImplementedError
