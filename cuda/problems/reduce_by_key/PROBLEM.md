# Reduce by key, as Thrust does it

Implement `thrust::reduce_by_key` for sums. Given `keys` and `values` of the same length, every **run of consecutive
equal keys** becomes one output: its key and the sum of its values. Return `[out_keys, out_sums]`.

Then use it for a group-by: with `sort_first` true, first sort the pairs by key with a **stable** sort (as
`thrust::stable_sort_by_key` would), so that each distinct key appears exactly once in the output.

Example: `solve([1, 1, 2, 1], [10, 20, 30, 40], False)` → `[[1, 2, 1], [30, 30, 40]]`;
`solve([1, 1, 2, 1], [10, 20, 30, 40], True)` → `[[1, 2], [70, 30]]`.
