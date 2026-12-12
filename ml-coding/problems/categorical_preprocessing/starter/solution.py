from typing import Literal, TypedDict


Table = list[list[float | str | None]]


class Split(TypedDict):
    train: list[list[float]]
    test: list[list[float]]


def solve(train: Table, test: Table, kinds: list[Literal["numeric", "categorical"]]) -> Split:
    """Fit imputers and one-hot categories on train, then transform train and test."""
    raise NotImplementedError
