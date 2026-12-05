# Hints for Critical path of a compute graph

## Hint 1

First validate: every name in `deps` must be an op. Then build, for each op, the list of ops that depend on it and the number of dependencies it is still waiting for.

## Hint 2

Kahn's algorithm: start a queue with the ops that wait for nothing. Pop an op, compute `finish = duration + max(finish of its deps, default 0)`, and decrease the waiting count of the ops that depend on it, queueing those that reach zero. If fewer ops come out of the queue than exist, there is a cycle.

## Hint 3

While computing an op's start time, also record `via[op]`: the dependency with that latest finish (the smallest name on a tie), or `None`. The path is the last-finishing op followed back through `via`, then reversed.
