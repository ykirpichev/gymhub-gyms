# Hints for The cheapest compute plan for any job size

## Hint 1

Two lines cross at most once. If one is lower at the midpoint of a range, on which half could the other still be lower somewhere?

## Hint 2

Store one line per node of a segment tree over `[-10^6, 10^6]`. Insert: keep the line that wins at `mid`; send the
loser to the half where it wins at that half's end (`lo` or `hi`), or drop it if it wins nowhere.

## Hint 3

Query `x`: walk root to leaf along the path containing `x`, and take the minimum of all stored lines evaluated at
`x`. Create children lazily: only nodes that a line reaches exist.
