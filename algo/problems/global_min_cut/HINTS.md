# Hints for The weakest split of a cluster network

## Hint 1

Merging two racks never creates a cut that did not exist before; it only removes cuts that would separate those two. Which merges are safe?

## Hint 2

Stoer-Wagner phase: start from any rack, then keep adding the outside rack with the largest total capacity into the
added set. The last rack added, `t`, alone against everyone else is a minimum `s–t` cut, where `s` was added just
before it.

## Hint 3

Keep an `n × n` capacity matrix. After each phase, record the cut of `t`, then merge `t` into `s` (add row and
column), and drop `t`. `n − 1` phases of `O(n²)` each.
