#### Approach

Track tokens, not blocks: the blocks a sequence holds are always `ceil(tokens / block_size)`, so a grow needs
`blocks(new) − blocks(old)`, which is 0 for most decode steps and 1 when a block fills. Failure must leave the state
untouched so the scheduler can choose what to do next.

#### Why paging matters

With contiguous allocation each sequence reserves its maximum length up front; with an 8k limit and an average output
of 500 tokens, most of the KV memory sits empty. Paging limits waste to less than one block per sequence, which is
what lets a server run several times more sequences per GPU, and it makes sharing possible: two sequences can point to
the same physical block for a common prefix, with copy-on-write when one diverges.

#### What the -1 means in a real server

Each decode step every running sequence may need a block. A scheduler that admitted too many requests must
**preempt** one: free its blocks and either swap them to CPU memory or recompute them later. Admission control (keep a
reserve of free blocks for running sequences) keeps preemption rare; preempting the most recently admitted request
keeps it fair.
