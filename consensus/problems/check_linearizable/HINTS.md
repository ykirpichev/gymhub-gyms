## Hint 1

Build the order one operation at a time. An operation can go next if no other remaining operation ended before it
started.

## Hint 2

Try every candidate, simulate the register, and backtrack when a read does not match.

## Hint 3

Remember `(set of operations placed, register value)` states you have already explored, as a bitmask.
