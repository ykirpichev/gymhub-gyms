# Hints for Count log lines in a time range

## Hint 1

The lines inside `[lo, hi]` sit next to each other in the sorted array. Which two indices bound them?

## Hint 2

Left end: the first index `i` with `timestamps[i] >= lo`. Right end: the first index `j` with `timestamps[j] > hi`. The answer is `j - i`.

## Hint 3

`bisect.bisect_left(timestamps, lo)` and `bisect.bisect_right(timestamps, hi)` compute exactly those two indices.
