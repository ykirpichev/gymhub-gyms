# Hints for Rectangle sums over an attention heatmap

## Hint 1

In one dimension, a range sum is the difference of two prefix sums. What is the 2D version of a prefix?

## Hint 2

Let `S[i][j]` be the sum of `grid[0..i-1][0..j-1]`, with a row and column of zeros in front. Build it with `S[i+1][j+1] = grid[i][j] + S[i][j+1] + S[i+1][j] - S[i][j]`.

## Hint 3

Rectangle `r1..r2, c1..c2` = `S[r2+1][c2+1] - S[r1][c2+1] - S[r2+1][c1] + S[r1][c1]`.
