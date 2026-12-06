# Hints for Most valuable eval jobs before their deadlines

## Hint 1

A set of jobs can be scheduled exactly when, for every `d`, at most `d` of them have deadline `<= d`. Run them in deadline order to check.

## Hint 2

Process jobs by increasing deadline, adding each to the chosen set. If the set now has more jobs than the current deadline, one must go: remove the least valuable.

## Hint 3

Keep the chosen values in a min-heap: `heappush(heap, value)`, then `if len(heap) > deadline: heappop(heap)`. The answer is `sum(heap)`.
