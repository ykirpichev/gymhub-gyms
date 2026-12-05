# Hints for GPU reservation calendar (lazy segment tree)

## Hint 1

Store arrays `mx`, `sm` and `lazy` of size `4n`. Node 1 covers `[0, n-1]`; node `i` with range `[lo, hi]` has children `2i` on `[lo, mid]` and `2i + 1` on `[mid + 1, hi]`. A query or update recurses only into children whose ranges overlap `[l, r]`, and stops at nodes fully inside: `O(log n)` nodes.

## Hint 2

Applying "add `x`" to a whole node: `mx[i] += x`, `sm[i] += x * (hi - lo + 1)`, `lazy[i] += x`. Before recursing into a node's children, push its tag: apply `lazy[i]` to both children and reset it to 0.

## Hint 3

After updating children, pull: `mx[i] = max(mx[2i], mx[2i+1])`, `sm[i] = sm[2i] + sm[2i+1]`. Recursion depth is only `log₂ n`, so recursion is fine here. To go faster in Python, avoid the push on queries: add the pending tags of the ancestors on the way down instead.
