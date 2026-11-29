#### Idea
A barrier is the only thing that orders two threads of a block. So cut the trace at barriers and, inside each piece,
look for a location touched by two threads with a write among the accesses. Sets of writers and readers per address
are enough.

#### How the real tool differs
`racecheck` works on real addresses and byte ranges, knows about `__syncwarp()` and warp-level ordering, and can group
its findings (`--racecheck-report analysis`) into a few root causes instead of thousands of byte-level reports. The
classification is the same, and write-write hazards are ranked as the most severe. A few intentional patterns (every
thread writing the *same* value) are benign, which is why the report gives severities instead of a verdict.

#### Pitfalls
- Treating a thread's read of its own write as a hazard.
- Forgetting the last epoch: a trace does not end with a barrier.
- Reporting an address once per pair of threads instead of once per epoch.
