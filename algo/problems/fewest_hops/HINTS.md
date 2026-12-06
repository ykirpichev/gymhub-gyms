# Hints for Fewest relay hops across a data-center row

## Hint 1

Which nodes can be reached in exactly one hop? In at most two? Do they form ranges?

## Hint 2

If nodes `0..e` can be reached in at most `h` hops, the nodes reachable in at most `h + 1` hops are `0..max(i + reach[i] for i <= e)`.

## Hint 3

Scan `i` from left to right with `end` (the current block's last node) and `far` (the farthest reach so far). When `i` passes `end`, count a hop and set `end = far`; if `far` did not move past `i - 1`, the end is unreachable.
