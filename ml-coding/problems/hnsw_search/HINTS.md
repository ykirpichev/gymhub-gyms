## Hint 1
Wrap `dist` in a dictionary so that a second request for the same item is free. The layers share items, so the wrapper must live for the whole query.

## Hint 2
Two heaps: items to expand, smallest first, and results, worst first. `heapq` is a min-heap, so store `(-distance, -id)` for the results.

## Hint 3
Mark an item as met when you first see it, not when you expand it. Whether it is deleted matters only at the moment you would add it to the results.
