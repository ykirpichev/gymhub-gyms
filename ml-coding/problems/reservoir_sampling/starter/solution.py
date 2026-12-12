import random
from typing import Iterable, TypeVar


T = TypeVar("T")


def solve(stream: Iterable[T], k: int, seed: int) -> list[T]:
    """Return a list of min(k, n) items sampled uniformly without replacement from the iterator `stream`."""
    raise NotImplementedError
