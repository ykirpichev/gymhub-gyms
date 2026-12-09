# Hints for The most frequent tokens in one pass

## Hint 1

Keep a hash map from token to counter, never more than `k` entries.

## Hint 2

Decrementing everything looks expensive, but each such step can be charged to `k + 1` stream items, so the total
work is `O(n)`.

## Hint 3

With `k = 1` this is the Boyer–Moore majority vote: a token that holds more than half the stream is always the one
left.
