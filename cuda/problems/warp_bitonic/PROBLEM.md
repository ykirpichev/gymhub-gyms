# A bitonic sort in one warp

Simulate the bitonic sorting network that a warp runs with `__shfl_xor_sync`. `lanes` holds one number per lane; its
length `n` is a power of two from 2 to 32.

```
for k in 2, 4, ..., n:
    for j in k/2, k/4, ..., 1:
        every lane i reads its partner p = v[i ^ j] (values from before this step)
        lower = (i & j) == 0
        ascending = (i & k) == 0
        v[i] = min(v[i], p) if lower == ascending else max(v[i], p)
```

Return the list of the lane values after **every** step, in order (the last entry is sorted ascending).

Example: `[3, 1, 4, 2]` → `[[1, 3, 4, 2], [1, 2, 4, 3], [1, 2, 3, 4]]`. Step `k = 2, j = 1` sorts lanes 0–1 ascending
and lanes 2–3 descending; `k = 4, j = 2` compares lanes two apart; `k = 4, j = 1` finishes.
