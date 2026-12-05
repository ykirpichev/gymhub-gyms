# Hints for Percentiles of any window (persistent segment tree)

## Hint 1

Sorting each window costs `O(L log L)` per query. For a single fixed window you could use a counting segment tree over value ranks: `cnt[node]` = how many values have a rank inside the node's range; the `k`-th smallest walks down choosing the child that contains it.

## Hint 2

Counts are subtractable: the number of values with rank in a range among `latency[l..r]` is `count_in_prefix(r + 1) - count_in_prefix(l)`. So you need the counting tree of every prefix. Storing `n` full trees is `O(n²)` memory.

## Hint 3

Store nodes in flat lists `left`, `right`, `cnt`; node 0 is an empty tree whose children are itself. Inserting rank `x` into version `v` creates `O(log n)` new nodes along the path to leaf `x`, each copying the old node and adding 1 to `cnt`, and points to the old subtree on the other side. For a query, walk the two roots `a = root[l]`, `b = root[r + 1]` together: `left_count = cnt[left[b]] - cnt[left[a]]`.
