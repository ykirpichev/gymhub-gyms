# Hints for Daily GPU usage from reservations

## Hint 1

How does the usage change from day `d - 1` to day `d`? Which reservations cause the change?

## Hint 2

Only reservations that start on day `d` (usage goes up) or end on day `d` (usage goes down). Record those changes in an array `diff` of length `days + 1`.

## Hint 3

`diff[start] += gpus`, `diff[end] -= gpus` for each reservation; then `usage[d] = diff[0] + ... + diff[d]`, a running sum.
