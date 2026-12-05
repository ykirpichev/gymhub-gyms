# Hints for A token sequence editor (implicit treap)

## Hint 1

Store nodes in parallel lists: `val`, `pri` (random), `size`, `total` (subtree sum), `rev` (lazy flag), `left`, `right`, with node 0 as the empty tree (`size[0] = 0`). After changing a node's children, recompute `size` and `total` from them.

## Hint 2

`split(t, k)`: if `t` is empty return `(0, 0)`. Push `t`'s flag down. If `size[left[t]] >= k`, split the left subtree and hang its right part as `t`'s new left child; otherwise split the right subtree with `k - size[left[t]] - 1`. `merge(a, b)`: the root is whichever has the higher priority; merge the other into the matching side.

## Hint 3

Pushing a reversal: swap the node's children and toggle the flag on each child. A sum query: split into `[0, l)`, `[l, r]`, `(r, end)`, read `total` of the middle root, and merge back. Recursion depth is the tree height, `O(log n)` expected, so recursion is fine.
