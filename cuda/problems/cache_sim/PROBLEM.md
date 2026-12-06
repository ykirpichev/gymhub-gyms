# Simulate a cache

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Simulate a set-associative cache with least-recently-used replacement. `addresses` are byte addresses in the order they
are accessed. The cache has lines of `line` bytes, `sets` sets and `ways` lines per set.

- An address belongs to line `address // line`, which lives in set `(address // line) % sets`.
- If the line is in its set, it is a hit. Otherwise it is a miss and the line is inserted; if the set already holds
  `ways` lines, the one used least recently (hit or inserted longest ago) leaves first.

Return `[hits, misses]`.

Example: `solve([0, 64, 128, 0, 4096, 8192, 0], 128, 4, 2)`: lines 0, 0, 1, 0, 32, 64, 0. Line 0 misses, then hits;
line 1 misses; line 0 hits; lines 32 and 64 both map to set 0 like line 0, so inserting 64 evicts line 0 (line 32 was
used more recently); the last access to line 0 misses → `[2, 5]`.
