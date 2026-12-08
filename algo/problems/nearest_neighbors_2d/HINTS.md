# Hints for Route each request to the nearest edge node

## Hint 1

Sort the nodes by x and split at the median. If a query is left of the split and its best distance so far is smaller than its distance to the split line, can a node on the right win?

## Hint 2

Build recursively: at depth `d` split on `x` if `d` is even, on `y` if odd. Store the median node at the split.

## Hint 3

Search: visit the near side first, then the far side only if `(query − split)² <= best`. Keep `<=` rather than `<`
so a tie with a smaller index on the far side is not skipped.
