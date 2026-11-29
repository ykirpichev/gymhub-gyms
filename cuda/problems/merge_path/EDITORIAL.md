#### Idea
A split `(i, j)` is right when everything taken comes before everything left: `a[i − 1] ≤ b[j]` and `b[j − 1] < a[i]`
(strict on one side because ties favour `a`). As `i` grows along the diagonal the second condition goes from false to
true exactly once, so a binary search on `a[i] <= b[j − 1]` finds the crossing.

#### How a GPU uses it
Choose diagonals `0, s, 2s, …`. Each thread (or block) searches its two diagonals and then merges `s` elements
sequentially, with no communication. Every worker gets exactly `s` outputs regardless of the data: this is the load
balancing that a naive "split `a` evenly and binary-search into `b`" lacks. Thrust's merge sort, set operations and
merge-based CSR SpMV are built on it.

#### Pitfalls
- Using `<` instead of `<=` in the search gives an unstable merge (ties from `b` first).
- Forgetting the bounds on `i`: with `diag > len(b)`, at least `diag − len(b)` elements must come from `a`.
