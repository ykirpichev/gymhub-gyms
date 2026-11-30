#### Approach

Keep, per sequence, its token count and its block table. An append computes how many blocks the new total needs, and
the difference with what the sequence already holds is how many to allocate. Check the free count **before**
allocating anything, so that a failed op leaves no half-allocated state. A min-heap of free ids gives the
lowest-numbered block in `O(log n)`; freeing pushes the blocks back.

Appending one token at a time (as decoding does) allocates a new block only every `block_size` tokens, and the waste
per sequence is at most `block_size − 1` slots: that is the whole memory argument of PagedAttention.

#### What a real engine adds

- **Preemption** instead of failure: when the pool runs out, the scheduler evicts a running sequence (swapping its
  blocks to CPU or dropping them to recompute later) so the others can continue.
- **Reference counts** so several sequences (beams, parallel samples, shared prefixes) can map the same physical
  block, with copy-on-write when one of them appends into a shared partial block.

**Interview focus:** all-or-nothing allocation, the block arithmetic, and what happens when memory runs out.
