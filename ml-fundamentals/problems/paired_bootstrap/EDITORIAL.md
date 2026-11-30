#### Approach

Pair by index: each resample draws whole examples, keeping A's and B's results on an example together. That is what
makes the bootstrap *paired*: the examples both models fail on stay in or out together, and their difficulty cancels
in the difference. The percentile interval is then read directly from the sorted differences.

#### Using it

If the interval excludes 0, the improvement is unlikely to be noise from the choice of test examples. Use at least
1,000 resamples in practice (the tests use a handful for readability), fix the random seed, and resample at the level
of independent units: whole documents or users, not sentences or clicks, when examples are grouped.

**Interview focus:** why pairing matters, and what the interval does and does not account for (it ignores training
randomness: rerun seeds for that).
