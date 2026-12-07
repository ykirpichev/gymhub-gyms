# Compact with a ballot

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Stream compaction](#/gym/gpu/compact) in the CUDA kernels lab.

Simulate warp-level stream compaction. `values` holds one value per lane (up to 32 lanes, lane 0 first) and `keep` a
0 or 1 per lane.

1. `mask` is the ballot of `keep`: bit `i` is set when `keep[i]` is 1.
2. A kept lane writes its value to slot `popcount(mask & ((1 << i) - 1))`: the number of kept lanes below it. Lanes
   that are not kept have slot `-1`.

Return `[mask, slots, out]`, where `out` is the compacted list.

Example: `values = [5, 7, 9, 11]`, `keep = [1, 0, 1, 1]` → mask `0b1101 = 13`, slots `[0, -1, 1, 2]`, out `[5, 9, 11]`.
