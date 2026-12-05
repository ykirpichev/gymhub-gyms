# Hints for Common ancestors in a checkpoint lineage (LCA)

## Hint 1

Find the root and compute `depth[v]` with a BFS from it over the children lists (do not recurse: the tree can be a chain). Then the naive LCA is: lift the deeper node until depths match, then lift both until they meet.

## Hint 2

Make the lifting fast. Let `up[0] = parent` (with the root pointing to itself) and `up[k][v] = up[k-1][up[k-1][v]]`. About 17 levels cover 100,000 nodes. To lift `v` by `d`, apply `up[k]` for every set bit `k` of `d`.

## Hint 3

After equalizing depths, if `a == b` you are done. Otherwise, for `k` from high to low: if `up[k][a] != up[k][b]`, move both up by `2^k`. They end just below the LCA, so return `up[0][a]`. Building each level is one list comprehension: `[prev[prev[v]] for v in range(n)]`, or `[prev[p] for p in prev]`.
