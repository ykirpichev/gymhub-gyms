## Hint 1

Keep a table `counts[i][c]` and add only the new tree's out-of-bag votes.

## Hint 2

`np.argmax` returns the first maximum, which is the smaller class.

## Hint 3

A boolean mask that starts as all `True` and is set to `False` at `samples[t]` gives the out-of-bag rows.
