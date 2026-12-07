## Hint 1

Run the starter and read the first violation: it names the rule and the simulated time.

## Hint 2

When a leader counts replicas to advance its commit index, which entries is it allowed to count?

## Hint 3

A follower must check that its entry at `prev_index` has term `prev_term` before accepting anything, and must only
delete entries that actually conflict. A late, reordered `append` must not cut off entries a newer one added.

## Hint 4

When a follower says no, the leader has to send from an earlier point. The starter never changes `next_index` on a
rejection.

## Hint 5

A voter must refuse a candidate whose last entry `(term, index)` is behind its own.
