#### Approach

The upper layers are a greedy walk with a beam of one. The bottom layer is best-first search with two heaps: what to expand next, and the best `ef` results.

The stopping rule makes it approximate and fast. When the closest item left to expand is worse than all `ef` results, its neighbours are unlikely to be better, so the search ends. A larger `ef` keeps more mediocre items alive, which lets the walk leave a local optimum.

Deleted items take part in expansion only. Removing them from the walk would cut the graph wherever they were a bridge.

#### A solution

```python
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
```

`(distance, id)` tuples make every comparison deterministic. The cache guarantees one distance per item across all layers.

#### What it costs

With degree `M`, about `ef · M` distances at the bottom plus a few dozen above. The heaps cost `O(log ef)` per item. In a real index the distances dominate, mostly through cache misses when loading vectors.

#### Pitfalls

- Marking items as met when they are expanded. Items with several expanded neighbours are then pushed and measured many times.
- Stopping when the closest item is worse than the **best** result. That is a beam of one.
- Skipping deleted neighbours entirely.
- Counting deleted items towards `ef`. The search then stops early and returns too few results.

#### Follow-up answers

- **Many deletions.** The walk measures items it cannot return, so a query needs more distances for the same `ef` live results. Recall holds up while the graph stays connected. Databases rebuild or relink a segment when its share of deleted items passes a limit.
- **A strict filter.** No. If 1% pass, the walk must expand about 100 items for each result and wanders far from the query. Below some selectivity it is faster to list the matching items and scan them exactly, and query planners switch on the estimated match count.
