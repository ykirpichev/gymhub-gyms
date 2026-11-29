#### Idea
`__match_any_sync` does the pairwise comparison in hardware and hands each lane the mask of its group. The lowest set
bit names a unique leader per group; the population count is the group's size.

#### Why bother
With skewed data, a naive histogram sends many atomics of one warp to the same address in the same cycle, and they
are served one after another. Grouping turns up to 32 atomics into one per distinct key. The same trick deduplicates
inserts into a GPU hash table, where two lanes inserting the same key at once would otherwise race for one slot.

#### Pitfalls
- `m & -m` isolates the lowest set bit; in CUDA use `__ffs(m) - 1`.
- The adds of the non-leaders must be skipped, not issued with zero: a skipped atomic costs nothing.
