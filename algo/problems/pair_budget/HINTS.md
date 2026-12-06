# Hints for Pairs of models that fit one GPU

## Hint 1

After sorting, if `sizes[lo] + sizes[hi] <= budget`, which other partners of `sizes[lo]` also fit?

## Hint 2

All of `sizes[lo+1..hi]` fit with `sizes[lo]`, so add `hi - lo` pairs and move `lo` right. If the pair does not fit, `sizes[hi]` is too big for any remaining partner: move `hi` left.

## Hint 3

Stop when the pointers meet. Each step moves one pointer, so the walk is `O(n)` after the `O(n log n)` sort.
