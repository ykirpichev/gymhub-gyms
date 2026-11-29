#### Idea
One pass that compares each key with its predecessor. On the GPU the same thing is three library primitives: a flag
per element (`key[i] != key[i - 1]`), a scan of the flags to number the runs, and a scatter-add (or a segmented
reduction) into the run's slot. That is why `reduce_by_key` is a few passes over memory, not one.

#### Why it only merges neighbours
Merging *all* equal keys would need a hash table or a sort, with very different costs. The library gives you the
cheap primitive and lets you choose: `sort_by_key` then `reduce_by_key` is the classic GPU group-by, and with integer
keys the sort is a radix sort. If the keys are already grouped (rows of a CSR matrix, tokens of a batch) you skip
the sort entirely.

#### Pitfalls
- Expecting a group-by from unsorted input.
- An unstable sort changes the order in which floating-point values are added, and with it the last bits of the sums.
