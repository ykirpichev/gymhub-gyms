# Is this history linearizable?

Write a linearizability checker for a single register (initial value `0`), the core of tools like Knossos and
Porcupine.

`history` is a list of operations `[client, kind, value, start, end]`: `kind` is `"write"` (it set the register to
`value`) or `"read"` (it returned `value`), and `start <= end` are the times the client sent the request and got the
answer. Return `True` if there is an order of all the operations such that:

- if one operation ended **before** another started (`a.end < b.start`), `a` comes first. Operations that overlap,
  including when one ends exactly when the other starts, may go in either order;
- every read returns the value of the latest write before it in the order, or `0` if there is none.

Otherwise return `False`. Histories have at most 12 operations.

Example: `solve([["a", "write", 1, 0, 10], ["b", "read", 0, 20, 30]])` → `False`: the write finished before the read
started, so the read had to see 1.
