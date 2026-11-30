# A paged KV-cache allocator

Write `solve(num_blocks, block_size, ops)` for a block allocator like vLLM's. A sequence holding `t` tokens needs
`ceil(t / block_size)` blocks. Process `ops` in order:

- `["add", rid, n]`: start sequence `rid` with an `n`-token prompt (`n ≥ 1`).
- `["grow", rid, n]`: sequence `rid` generates `n` more tokens; it needs extra blocks only if it crosses block
  boundaries.
- `["free", rid]`: sequence `rid` finishes and returns all its blocks.

An `add` or `grow` that needs more blocks than are free **fails** and changes nothing. For each op return the number
of free blocks after it, or `-1` if it failed. `rid`s in `grow` and `free` always name running sequences.

```
solve(4, 16, [["add", "a", 20], ["add", "b", 30], ["grow", "a", 12], ["grow", "a", 1], ["free", "b"], ["grow", "a", 1]])
-> [2, 0, 0, -1, 2, 1]
```

`a` takes 2 blocks for 20 tokens and `b` 2 for 30. `a` grows to 32 tokens, still 2 blocks. One more token needs a
third block and none is free, so it fails (a real server would preempt someone). After `b` finishes it succeeds.

#### Follow-ups

- When a `grow` fails, which sequence would you preempt, and do you swap or recompute it?
- How does block size trade internal fragmentation against kernel efficiency and table size?
