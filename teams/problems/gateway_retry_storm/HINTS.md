## Hint 1 (lead)

ring, limiter and breaker are exact state machines and arithmetic: agents, in parallel. retry is the
post-mortem's policy: a person owns it or approves it, rule by rule, against the worked examples. The
gateway replay only runs after all four pass.

## Hint 2 (ring)

Bounded loads: the cap counts the request being placed (total + 1) and only the replicas that are up.
Start at the first point >= the key's point, wrap around, and skip replicas that are down or at the cap.

## Hint 3 (limiter)

Refill lazily, by whole ticks since the last refill, capped at capacity; an older `now` refills nothing.
The wait is a ceiling: the bucket must hold the whole cost.

## Hint 4 (breaker)

Count consecutive failures only while closed. Half-open means one probe at a time; only the probe's answer
moves the breaker, and a failed probe doubles the cooldown (up to the max).

## Hint 5 (retry)

The rules are ordered: output first, then kind, attempts, timing, deadline, and only then money. The free
interactive retry does not touch the budget. `decide` must not change its arguments.
