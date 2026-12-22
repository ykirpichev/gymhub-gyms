## Hint 1

Combine the two rules: usable events in the window have `t − window < s ≤ t − delay`.

## Hint 2

Per card, sort the times and build prefix sums of the amounts. Two `bisect_right` calls give the two ends.

## Hint 3

When `window ≤ delay` the interval is empty; make sure the count doesn't go negative.
