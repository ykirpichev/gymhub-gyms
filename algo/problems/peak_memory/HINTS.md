# Hints for Peak memory of a training step

## Hint 1

The amount of live memory is a step function of time that only changes at starts and ends. You only need to evaluate it there.

## Hint 2

Make two events per allocation: `(start, +size)` and `(end, -size)`. Sort them by time and keep a running sum.

## Hint 3

Several events can share a time. Apply all of them, then compare the sum with the best so far. Use `>` (not `>=`) when you update the peak, so you keep the earliest time.
