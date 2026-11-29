## Hint 1

Collect the messages of a step first, then apply them.

## Hint 2

After reduce-scatter, GPU `g` holds the complete sum of chunk `(g + 1) % P`.
