# Bank conflict degree

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. The CUDA kernels for this track are in the CUDA kernels lab, starting with [Matrix transpose](#/gym/gpu/transpose).

Given the 4-byte word index each lane of a warp reads from shared memory (`words`, up to 32 entries), return the
conflict degree: the largest number of *distinct* words that fall in the same bank (bank = `word % 32`). Lanes reading
the same word share a broadcast and count once. An empty list has degree 0.

Example: `[0, 2, 4, …, 62]` (stride 2): banks 0, 2, …, 30, each holding two distinct words → `2`.
