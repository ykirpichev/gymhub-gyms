# Hints for The two closest base stations

## Hint 1

Split the points by x into two halves. Where can the closest pair be?

## Hint 2

With `d` the best squared distance found in either half, only points whose `(x − x_mid)² < d` can be part of a closer
crossing pair.

## Hint 3

Walk the strip in order of `y`; for each point compare it only with the following points while `(Δy)² < d`. Have each
recursive call return its points sorted by `y` and merge the two lists, so no level needs a full sort.
