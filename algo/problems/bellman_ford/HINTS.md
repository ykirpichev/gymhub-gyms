# Hints for Region hops with rebates

## Hint 1

Why can't you finalise the closest region first, as Dijkstra does, when edges can be negative?

## Hint 2

Relax every edge `n − 1` times: `dist[v] = min(dist[v], dist[u] + w)` whenever `dist[u]` is known. Stop as soon as a
whole round changes nothing.

## Hint 3

After `n − 1` rounds, run one more. If any edge from a reached region still lowers a distance, return `[]`.
