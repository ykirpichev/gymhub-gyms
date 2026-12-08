# Hints for The p99 latency without sorting

## Hint 1

After partitioning around a pivot you know exactly how many values are smaller. Which side can you throw away?

## Hint 2

Use a three-way split (less, equal, greater). A two-way split puts all copies of the pivot on one side and goes
quadratic when every value is equal.

## Hint 3

Pick the pivot at random. A fixed choice such as the first element is quadratic on sorted input.
