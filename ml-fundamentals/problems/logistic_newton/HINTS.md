## Hint 1

Append a column of ones, and use a penalty vector whose last entry is 0.

## Hint 2

The loss is `np.logaddexp(0, z) - y * z`. For the probability, clip `z` to about ±500 first or use a two-branch sigmoid.

## Hint 3

After computing a Newton step, try the full step, then half of it, and so on, until the loss doesn't increase.
