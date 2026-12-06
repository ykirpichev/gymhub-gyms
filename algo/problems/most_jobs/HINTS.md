# Hints for Most jobs on one GPU

## Hint 1

Greedy choices to consider: shortest job first, earliest start first, earliest end first. Find a small counter-example for two of them.

## Hint 2

Earliest start fails on `[[0, 10], [1, 2], [3, 4]]`; shortest fails on `[[0, 5], [4, 7], [6, 11]]`. Earliest end never fails.

## Hint 3

Sort by end. Keep the end of the last job taken; take a job if its start is `>=` that end.
