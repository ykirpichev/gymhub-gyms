# Hints for Shortest run of batches that reaches a token target

## Hint 1

Fix the right end `r`. Which left ends `l` give a sum of at least `target`? Do they form a range?

## Hint 2

Because every value is positive, the sum of `tokens[l..r]` falls as `l` grows. So for each `r` there is a largest good `l`, and that best `l` never moves left as `r` moves right.

## Hint 3

Keep `l` and a running sum. For each `r`: add `tokens[r]`; while the sum is still `>= target`, record `r - l + 1`, subtract `tokens[l]` and move `l` right.
