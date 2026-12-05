# Hints for Shard load with a Fenwick tree

## Hint 1

Use a 1-indexed array `tree` of size `n + 1`. `add(i, d)`: for `j = i + 1`, while `j <= n`: `tree[j] += d; j += j & -j`. `prefix(i)` (sum of shards `0 .. i-1`): for `j = i`, while `j > 0`: `s += tree[j]; j -= j & -j`.

## Hint 2

`sum l r` is `prefix(r + 1) - prefix(l)`. For `find k`, keep the total in a separate variable to answer `-1` quickly.

## Hint 3

Descend: `pos = 0`, and for `step` = the largest power of two `<= n`, then halving: if `pos + step <= n` and `tree[pos + step] < k`, then `pos += step; k -= tree[pos]`. At the end, `pos` (0-indexed) is the answer: `pos` 1-indexed shards hold fewer than `k` tokens, so the `k`-th token is in shard `pos`. This needs non-negative counts, which the rules guarantee.
