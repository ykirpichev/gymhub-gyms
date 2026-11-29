#### Idea
Two recurrences, one per engine. A load waits for the previous load and for its buffer; the math waits for its tile and
for the previous math. With one stage the buffer constraint chains everything: `tiles × (load + math)`. With two
stages the result is `load + tiles × math` when math is slower, and `tiles × load + math` when loading is slower:
`max(load, math)` per tile plus a one-off start-up.

#### Why more than two stages
In this model a third stage changes nothing. On hardware, load time varies (L2 hit or miss, TLB, contention from other
SMs), and extra stages let the loader run ahead during cheap loads so that the math never waits. CUTLASS's Hopper
kernels typically use 3 to 7 stages. Each stage costs shared memory, which can cost occupancy or force a smaller tile.

#### Pitfalls
- Refilling a buffer before the math that reads it has finished: in CUDA that is the missing `__syncthreads()` (or
  mbarrier wait) at the bottom of the loop.
- Starting all loads at time 0: the memory system is one resource, so loads are modelled one after another.
