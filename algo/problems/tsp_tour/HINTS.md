# Hints for Minimum-cost tour with subset dynamic programming

## Hint 1

Suppose you are partway through the trip. What do you need to know about the past to finish optimally?

## Hint 2

The set of visited centres and the current one. Leave centre `0` out of the mask: subsets of the other `n − 1`
centres keep the table at `2^(n−1) · (n − 1)` entries.

## Hint 3

Go through the masks in increasing order; removing a bit makes a smaller number, so it is already filled. Close
the loop at the end with `dist[j][0]`.
