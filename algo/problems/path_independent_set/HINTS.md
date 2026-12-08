# Hints for Checkpoint stations on a ring road

## Hint 1

Does the best answer use the last stage or not? What remains in each case?

## Hint 2

Let `best[i]` be the best total for the first `i` stages (`best[0] = 0`). Then
`best[i] = max(best[i − 1], best[i − 2] + values[i − 1])`.

## Hint 3

Recover the stages by walking `i` down from `n`: if `best[i] == best[i − 1]`, skip stage `i − 1`; otherwise take it
and jump to `i − 2`.
