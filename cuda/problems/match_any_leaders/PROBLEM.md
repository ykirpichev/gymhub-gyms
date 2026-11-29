# Group equal keys in a warp

Thirty-two lanes each want to add 1 to the histogram bin `keys[i]`. To avoid contention inside the warp, lanes with
equal keys elect a leader that performs one atomic add for the whole group. Simulate it (`keys` has up to 32 entries):

1. `masks[i]`: the result of `__match_any_sync` for lane `i`, a bitmask with bit `j` set when `keys[j] == keys[i]`.
2. `leaders[i]`: the lowest lane in `masks[i]` (`__ffs(mask) - 1`).
3. `adds[i]`: the amount lane `i` adds atomically: the population count of its mask if it is the leader, else 0.

Return `[masks, leaders, adds]`.

Example: `keys = [7, 3, 7, 7]` → masks `[13, 2, 13, 13]`, leaders `[0, 1, 0, 0]`, adds `[3, 1, 0, 0]`.
