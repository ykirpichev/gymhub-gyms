# Hints for Shortest log window that covers every tag

## Hint 1

Write `need[tag]` = how many more of `tag` the window must gain, starting from the counts in `required`, and `missing` = the sum of the positive `need` values.

## Hint 2

When event `x` enters: if `need[x] > 0`, `missing -= 1`; then `need[x] -= 1` (it may go negative: a surplus). When it leaves: `need[x] += 1`; if `need[x] > 0`, `missing += 1`.

## Hint 3

For each `r`, add `events[r]`; then while `missing == 0`, record `r - l + 1` and remove `events[l]`. Tags not in `required` start at `need = 0` and never make anything missing.
