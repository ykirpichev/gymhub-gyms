## Hint 1

Find the row and column coordinates where the label is valid using `np.nonzero`.

## Hint 2

Form `row * k + ids[row, col]`. Gather `w[row, col]` in that same order.

## Hint 3

Reserve `len(ids) * k` bins even if every vote is padding.
