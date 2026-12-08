# Hints for Trim a feature map by one column

## Hint 1

What is the cheapest seam that ends at a given pixel, in terms of the row above?

## Hint 2

`dist[r][c] = energy[r][c] + min of dist[r − 1][c − 1 .. c + 1]` (only the columns that exist). The first row is
just `energy[0]`.

## Hint 3

Store, per pixel, the column of the winning parent. Start at the cheapest pixel of the last row and follow those
columns up, then reverse.
