# Hints for Split layers into equal shards

## Hint 1

Quick rejections: `sum(sizes) % k != 0`, or a layer larger than `target = sum // k`.

## Hint 2

Fill one device at a time. If the used layers are given by a bitmask `mask`, the current device's fill is `sum(mask) % target`, so `mask` alone is the whole state.

## Hint 3

`can(mask)`: if `mask` uses every layer, return True. Otherwise try each unused layer `i` with `fill + sizes[i] <= target`, and return True if `can(mask | 1 << i)`. Cache `can` with `functools.lru_cache`: there are at most `2^n` masks.
