## Hint 1

The average of per-replica p99s is not the fleet's p99: a replica with 300 requests counts as much as
one with 9,000. Merge the histograms first, then take one quantile.

## Hint 2

The counts are cumulative. The rank test is "cumulative count at least r", with `r = ceil(q x n)`.

## Hint 3

For an exact `ceil(q x n)`, use `fractions.Fraction(str(q))`, or `decimal`.
