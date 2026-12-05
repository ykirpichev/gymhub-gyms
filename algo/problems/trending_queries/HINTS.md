# Hints for Trending queries

## Hint 1

Skip entries outside `(now - window, now]`. For the rest, keep `count[query]` and `last[query]` (the largest `t` seen).

## Hint 2

Turn the three rules into one sort key that is smallest for the best query: `(-count[q], -last[q], q)`.

## Hint 3

`heapq.nsmallest(k, count, key=...)` keeps a heap of size `k` and returns the result already ordered best first.
