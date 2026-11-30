# Count heavy hitters with a count-min sketch

Write `solve(width, params, stream, queries)`.

- The sketch has one row per entry of `params`; row `r` with `params[r] = [a, b]` hashes an integer key `x` to column
  `((a * x + b) % 2147483647) % width`.
- Adding a key increments its column in **every** row by 1.
- The estimate for a key is the **minimum** over rows of its column's counter.

Add every key of `stream` (integers) in order, then return the list of estimates for `queries`.

```
solve(4, [[1, 0], [3, 1]], [1, 2, 5, 1], [1, 5, 7]) -> [3, 3, 0]
```

Row 0 maps 1, 5 to column 1 and 2 to column 2; row 1 maps 1 to 0, 2 to 3, 5 to 0. Keys 1 and 5 share a column in both rows,
so both estimates are 3 (true counts 2 and 1): collisions only ever add.

#### Follow-ups

- Why does the sketch never under-count?
- How would you keep "top 100 items by clicks in the last hour" with a sketch and a heap?
