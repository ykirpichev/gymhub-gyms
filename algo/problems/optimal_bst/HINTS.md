# Hints for A lookup tree shaped by traffic

## Hint 1

Fix the root `r`. What do the left and right subtrees contain, and what happens to their costs when they hang one level lower?

## Hint 2

Let `cost[i][j]` be the best total for keys `i..j` alone (`0` when empty). Then
`cost[i][j] = (freq[i] + ... + freq[j]) + min over r in i..j of (cost[i][r − 1] + cost[r + 1][j])`.

## Hint 3

Fill by interval length 1, 2, ..., n so the smaller intervals are ready. Prefix sums give the range sums in
`O(1)`.
