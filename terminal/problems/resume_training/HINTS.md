## Hint 1

List everything in `Trainer` that changes from one step to the next. A checkpoint that leaves out any
of it cannot resume exactly.

## Hint 2

The random generator is state too: both the shuffle and the gradient noise draw from it.
`random.Random.getstate()` / `setstate()` capture it, but `setstate` wants tuples, and JSON gives
lists back.

## Hint 3

Mid-epoch, the shuffled order and the position in it matter. The step count drives the learning
rate; recomputing it from the epoch is wrong whenever an epoch has a dropped partial batch.
