## Hint 1
Turn `X` into an integer matrix once: `np.searchsorted(edges[j], X[:, j], side="left")`. Code `c` means the row goes left at every edge `e >= c`.

## Hint 2
For one node and one feature, `np.bincount(codes, weights=g, minlength=len(edges) + 1)` is the gradient histogram. Its cumulative sum, without the last bin, is `GL` for every edge at once.

## Hint 3
Keep the row indices of each node. Splitting a node partitions its indices, so a whole level costs one pass over the rows per feature.
