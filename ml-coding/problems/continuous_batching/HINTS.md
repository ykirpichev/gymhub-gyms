## Hint 1

Loop over `t` until every request has finished; keep a queue of waiting indices and a list of running ones with
their remaining steps.

## Hint 2

A request that arrives at step `t` can join at step `t` if a slot is free.
