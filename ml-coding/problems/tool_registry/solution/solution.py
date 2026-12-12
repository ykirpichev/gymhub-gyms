import inspect
from typing import Callable, Literal, TypedDict


ToolType = Literal["string", "integer", "number", "boolean", "array", "object"]


class Status(TypedDict):
    ok: bool


class ToolResult(Status, total=False):
    result: object
    error: str
    details: list[str]
    message: str


class RegisteredTool(TypedDict):
    fn: Callable[..., object]
    schema: dict[str, ToolType]
    required: set[str]
    side_effect: bool


ACCEPTS = {
    "string": {"string"},
    "integer": {"integer"},
    "number": {"integer", "number"},
    "boolean": {"boolean"},
    "array": {"array"},
    "object": {"object"},
}


def json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        fn: Callable[..., object],
        schema: dict[str, ToolType],
        side_effect: bool = False,
    ) -> None:
        if name in self.tools:
            raise ValueError(f"tool {name!r} is already registered")
        params = inspect.signature(fn).parameters
        required = {p for p, info in params.items() if info.default is inspect.Parameter.empty}
        for arg, kind in schema.items():
            if arg not in params:
                raise ValueError(f"{name}: schema names {arg!r}, which is not a parameter")
            if kind not in ACCEPTS:
                raise ValueError(f"{name}: unknown type {kind!r} for {arg!r}")
        if required - set(schema):
            raise ValueError(f"{name}: required parameters missing from the schema: {sorted(required - set(schema))}")
        self.tools[name] = {"fn": fn, "schema": dict(schema), "required": required, "side_effect": side_effect}

    def _validate(self, tool: RegisteredTool, args: dict[str, object]) -> list[str]:
        details = []
        for arg in sorted(set(args) | tool["required"]):
            if arg not in args:
                details.append(f"missing required argument: {arg}")
            elif arg not in tool["schema"]:
                details.append(f"unexpected argument: {arg}")
            elif json_type(args[arg]) not in ACCEPTS[tool["schema"][arg]]:
                details.append(f"{arg}: expected {tool['schema'][arg]}, got {json_type(args[arg])}")
        return details

    def call(self, name: str, args: dict[str, object], approved: bool = False) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return {"ok": False, "error": "unknown_tool"}
        details = self._validate(tool, args)
        if details:
            return {"ok": False, "error": "invalid_arguments", "details": details}
        if tool["side_effect"] and not approved:
            return {"ok": False, "error": "approval_required"}
        try:
            result = tool["fn"](**args)
        except Exception as exc:
            return {"ok": False, "error": "tool_error", "message": f"{type(exc).__name__}: {exc}"}
        return {"ok": True, "result": result}
