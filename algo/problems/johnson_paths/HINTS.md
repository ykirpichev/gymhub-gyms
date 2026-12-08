# Hints for Many route queries on a sparse mesh

## Hint 1

Adding a constant to every weight does not preserve shortest paths (paths with more hops get penalised). What kind of change does?

## Hint 2

Give each service a number `h[v]`, and change each hop to `w + h[u] − h[v]`. What happens to the length of a whole
route? Which `h` makes every new weight non-negative?

## Hint 3

Run Bellman-Ford from a virtual source with a `0` hop to every service to get `h` (and to detect negative cycles).
Then run Dijkstra once per distinct query source, and convert back: `d(s, t) = d'(s, t) − h[s] + h[t]`.
