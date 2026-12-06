# Count log lines in a time range

**Level:** easy   **Teaches:** binary search on a sorted array, lower and upper bounds, `bisect`

## Task

A training job writes a log line at each timestamp in `timestamps`, which is **sorted** in non-decreasing order (two
lines can share a timestamp). For each query `[lo, hi]`, return how many log lines have `lo <= t <= hi`.

## Arguments

| Name         | Type              | Role                                                     |
| ------------ | ----------------- | -------------------------------------------------------- |
| `timestamps` | `list[int]`       | sorted, non-decreasing; may be empty                      |
| `queries`    | `list[list[int]]` | pairs `[lo, hi]`; `lo > hi` is allowed and counts nothing |
| returns      | `list[int]`       | one count per query, in query order                       |

## Example

```
timestamps = [3, 5, 5, 8, 12, 12, 12, 20]
queries    = [[5, 12], [0, 2], [12, 12], [9, 30]]
result     = [6, 0, 3, 4]
```

`[5, 12]` holds 5, 5, 8, 12, 12, 12.

## How to think about it

The lines in `[lo, hi]` form one contiguous block of the sorted array. Its left end is the first index whose value is
`>= lo` (the lower bound), its right end is the first index whose value is `> hi` (the upper bound). The count is the
difference.

## Tests

Empty logs, ranges before, after and between all lines, repeated timestamps at both ends, `lo > hi`, and random
inputs. Benchmark: 200,000 timestamps and 200,000 queries. `bench` fails if the median is over **800 ms** in Python;
scanning the array for each query takes minutes.
