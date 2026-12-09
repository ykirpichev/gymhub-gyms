# Hints for Route cache keys to shards as nodes come and go

## Hint 1

Keep all points in one sorted structure keyed by position, each remembering its node.

## Hint 2

A lookup is the successor of `mix64(x)`: binary search in a sorted list, `lower_bound` on a `std::map`, or
`range(h..)` on a Rust `BTreeMap`. Wrap to the first point if you fall off the end.

## Hint 3

Removing a node: recompute its `v` positions and delete exactly those.
