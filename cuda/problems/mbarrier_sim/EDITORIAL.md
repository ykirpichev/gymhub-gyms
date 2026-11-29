#### Idea
Two counters and a phase. The phase advances only when both counters are zero, whichever reaches zero last. A waiter
does not ask "is the barrier complete?" (it is always in *some* phase) but "has phase parity `p` completed?".

#### The pattern in a kernel
For a stage's `full` barrier with `count = 1`: the producer calls `arrive.expect_tx(bytes of A + bytes of B)` once
and issues two TMA loads on the same barrier. The phase completes when the last byte lands. The consumer waits with the
parity of the stage's current round: 0 the first time the ring reaches this stage, 1 the next time, and so on.

#### Pitfalls
- **Stale parity.** After two completions the phase has the original parity again (the sixth test). A consumer that
  does not flip its parity each time around the ring either deadlocks or reads a tile that is still being written.
- **`expect` after the copy completes.** Announce the bytes before (or atomically with) issuing the load; otherwise
  the phase can complete on the arrival alone.
- **Wrong byte count.** If the announced bytes differ from what TMA delivers, the phase never completes: the kernel
  hangs. Out-of-bounds tiles still deliver the full box, zero-filled.
