# Hints for Approximate token counts in fixed memory

## Hint 1

Compute the `d` columns once per op; the estimate is the minimum of those `d` counters.

## Hint 2

Plain update: add `c` to all `d` counters. Conservative: target `= estimate + c`, then lift each counter to at
least the target, never lowering one.

## Hint 3

Mind the wrap: `mix64(x) + r` is taken modulo 2⁶⁴ before it is hashed again. Hashing again matters: with plain
`(mix64(x) + r) mod w` the rows would be shifted copies of each other, and two items that collide in one row would
collide in every row.
