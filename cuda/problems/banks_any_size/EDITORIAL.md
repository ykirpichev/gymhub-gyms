#### Idea
Banks are defined on 4-byte words, so translate every access to the words it overlaps and count distinct words per
bank. A `double` is two words in two neighbouring banks; a warp of them covers 64 words, two per bank, so it takes two
passes. Elements smaller than a word pack several lanes into one word, which the bank serves once.

#### What it means for a kernel
- 16-byte `float4` reads from shared memory take 4 passes per warp: the same as four scalar reads, so nothing is lost,
  but nothing is gained on the shared-memory side either.
- FP16 and FP8 tiles halve and quarter the number of words a warp touches. That is one more reason low precision
  speeds up the data movement of a GEMM, not only its math.

#### Pitfalls
- Counting lanes instead of distinct words: a broadcast is free.
- Forgetting that a misaligned element overlaps two words.
