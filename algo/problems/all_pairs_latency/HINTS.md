# Hints for A latency table for the whole mesh

## Hint 1

Restrict which services a route may pass through. If only services below `k` are allowed, how does adding `k` change the best route from `i` to `j`?

## Hint 2

`dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])` for every `k` in the outer loop, then `i`, then `j`. The
order of the loops matters: `k` must be outermost.

## Hint 3

After each `k`, check whether some `dist[i][i] < 0` and stop: values in a graph with a negative cycle can grow huge
very quickly.
