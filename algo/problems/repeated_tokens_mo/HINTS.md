# Hints for Which tokens repeat inside each window?

## Hint 1

If you know the answer for `[l, r]`, how cheaply can you get the answer for `[l, r + 1]` or `[l + 1, r]`?

## Hint 2

Keep `count[token]` for the current window and the number of tokens whose count is at least 2. Adding a token whose
count becomes 2 adds one; removing a token whose count was 2 subtracts one.

## Hint 3

Sort the queries by `(l // B, r)` (reverse `r` on odd blocks), with `B` about `n / sqrt(q)`, and move the window
from query to query. Store answers by original index.
