# A paged KV-cache allocator

Simulate the block manager of a paged KV cache with `num_blocks` physical blocks (ids `0 .. num_blocks - 1`) of
`block_size` tokens each. Process `ops` in order:

- `["append", seq, n]`: sequence `seq` (a string) grows by `n ≥ 1` tokens. It needs
  `ceil(tokens / block_size)` blocks in total; allocate the missing ones, each time taking the **lowest-numbered** free
  block, and add them to the end of its block table. If there are not enough free blocks, the op **fails**: nothing
  changes, and its index goes in the failed list.
- `["free", seq]`: return all of the sequence's blocks to the free pool and forget the sequence (freeing an unknown
  sequence does nothing).

Return `{"tables": {seq: [block ids]}, "free": number_of_free_blocks, "failed": [op indices]}` for the sequences that
exist at the end.
