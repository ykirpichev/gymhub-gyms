# Hints for Balance pipeline stages

## Hint 1

Write `stages_needed(B)`: walk the layers, and open a new stage whenever the next layer would push the current stage over `B`. Does `stages_needed` go up or down as `B` grows?

## Hint 2

It never goes up. So the bottlenecks that work form a range `[answer, ∞)`: binary-search between `max(costs)` (a layer can't be split) and `sum(costs)` (one stage).

## Hint 3

Build the sizes with the answer `B`: stage `s` takes layers while they fit under `B` **and** at least one layer is left for each of the `stages - s - 1` later stages. Taking as much as possible early never makes the rest infeasible, because a shorter remainder never needs more stages.
