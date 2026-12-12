from collections import Counter
from typing import Literal, TypedDict


Table = list[list[float | str | None]]


class Split(TypedDict):
    train: list[list[float]]
    test: list[list[float]]


Kinds = list[Literal["numeric", "categorical"]]
Plan = tuple[Literal["numeric"], float] | tuple[Literal["categorical"], str | None, list[str]]


def solve(train: Table, test: Table, kinds: list[Literal["numeric", "categorical"]]) -> Split:
    _validate(train, kinds, "train")
    _validate(test, kinds, "test")
    plans = [_fit_column(train, kinds, j) for j in range(len(kinds))]
    return {"train": [_encode(row, plans) for row in train], "test": [_encode(row, plans) for row in test]}


def _validate(rows: Table, kinds: Kinds, name: str) -> None:
    for row in rows:
        if len(row) != len(kinds):
            raise ValueError(f"{name} row has {len(row)} columns, expected {len(kinds)}")
        for value, kind in zip(row, kinds):
            if kind == "numeric":
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    raise ValueError("numeric cells must be numbers or null")
            elif kind == "categorical":
                if value is not None and not isinstance(value, str):
                    raise ValueError("categorical cells must be strings or null")
            else:
                raise ValueError(f"unknown kind {kind!r}")


def _fit_column(train: Table, kinds: Kinds, index: int) -> Plan:
    observed = [row[index] for row in train if row[index] is not None]
    if kinds[index] == "numeric":
        return ("numeric", _median([float(x) for x in observed if isinstance(x, (int, float))]))
    if not observed:
        return ("categorical", None, [])
    values = [x for x in observed if isinstance(x, str)]
    return ("categorical", _mode(values), sorted(set(values)))


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float(ordered[mid - 1] + ordered[mid]) / 2.0


def _mode(values: list[str]) -> str:
    counts = Counter(values)
    best = max(counts.values())
    return min(value for value, count in counts.items() if count == best)


def _encode(row: list[float | str | None], plans: list[Plan]) -> list[float]:
    encoded = []
    for value, plan in zip(row, plans):
        if plan[0] == "numeric":
            encoded.append(float(plan[1] if value is None else value))
            continue
        _, mode, categories = plan
        if value is None:
            value = mode
        one_hot = [0.0] * (len(categories) + 1)
        position = categories.index(value) if isinstance(value, str) and value in categories else -1
        one_hot[position] = 1.0
        encoded.extend(one_hot)
    return encoded
