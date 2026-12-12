from typing import TypedDict


class Property(TypedDict, total=False):
    type: str
    enum: list[object]


class Schema(TypedDict, total=False):
    type: str
    properties: dict[str, Property]
    required: list[str]
    additionalProperties: bool


def solve(schema: Schema, args: object) -> list[str]:
    """Return the sorted list of validation error strings for args against schema ([] when valid)."""
    raise NotImplementedError
