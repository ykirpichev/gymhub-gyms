# Hints for When does the cold plate leak?

## Hint 1

Number the cells `r·n + c`. When a cell opens, which other cells can it join?

## Hint 2

Use union-find over the cells. To ask "is any top cell connected to any bottom cell?" in one call, add two extra
sites: TOP and BOTTOM.

## Hint 3

Open cell `(r, c)`: union it with each open neighbour, with TOP if `r == 0`, with BOTTOM if `r == n − 1`. After
each step, check `find(TOP) == find(BOTTOM)`.
