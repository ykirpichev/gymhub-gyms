import heapq
from collections.abc import Callable
from functools import cache


Graph = dict[int, list[int]]


def solve(
    dist: Callable[[int], float],
    layers: list[Graph],
    entry: int,
    deleted: set[int],
    ef: int,
    k: int,
) -> list[int]:
    @cache
    def key(i: int) -> tuple[float, int]:
        return dist(i), i

    here = entry
    for graph in layers[:-1]:
        while True:
            closest = min([here, *graph[here]], key=key)
            if closest == here:
                break
            here = closest

    graph = layers[-1]
    met = {here}
    to_expand = [key(here)]
    results: list[tuple[float, int]] = []  # negated keys, so the worst is on top

    def offer(i: int) -> None:
        if i not in deleted:
            d, _ = key(i)
            heapq.heappush(results, (-d, -i))
            if len(results) > ef:
                heapq.heappop(results)

    def beats_worst(item: tuple[float, int]) -> bool:
        return len(results) < ef or item < (-results[0][0], -results[0][1])

    offer(here)
    while to_expand:
        item = heapq.heappop(to_expand)
        if len(results) == ef and item > (-results[0][0], -results[0][1]):
            break
        for neighbour in graph[item[1]]:
            if neighbour not in met:
                met.add(neighbour)
                if beats_worst(key(neighbour)):
                    heapq.heappush(to_expand, key(neighbour))
                    offer(neighbour)
    return [-i for _, i in sorted(results, reverse=True)[:k]]
