# Hints for Longest chain of improving checkpoints

## Hint 1

Compute `longest[i]`: the length of the longest strictly decreasing chain starting at `i`. The `O(n^2)` recurrence is `longest[i] = 1 + max(longest[j] for j > i if losses[j] < losses[i])`.

## Hint 2

To do it in `O(n log n)`, walk `i` from right to left with a `tails` list (patience sorting): read right to left, `tails[L-1]` holds the smallest value that can end an increasing run of length `L` in the part already scanned. `pos = bisect_left(tails, losses[i])` gives `longest[i] = pos + 1`; then set or append `tails[pos] = losses[i]`.

## Hint 3

Build the chain greedily: `need = max(longest)`, `bound = +inf`, and scan `i` from the left. Take the first `i` with `longest[i] >= need` and `losses[i] < bound`, append it, set `bound = losses[i]` and decrease `need`. Continue the scan after `i`. Taking the smallest feasible index at each step gives the lexicographically smallest chain, and the scan is `O(n)` in total.
