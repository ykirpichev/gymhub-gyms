#### Idea
The calculator from the execution track, run over a list, with the name of the binding limit kept. The limiter is
what tells you which knob to turn: registers (unroll less, or cap them), shared memory (a smaller tile or fewer
stages), warps (already full), or block slots (blocks too small).

#### What a sweep is for
The configuration with the most resident warps is the one to **try first** for a latency-bound kernel, not the
answer. Real autotuners (the ones in Triton's and CUTLASS's benchmarks, or a 20-line script of your own) time every
candidate, because the model ignores spills, barriers and how much work each thread has in flight. A compute-bound
kernel is often fastest at one of the *lowest* occupancies in the list.

#### Pitfalls
- Allocating registers per thread: the hardware allocates per warp, in units, so 33 registers cost as much as 40.
- Rounding warps per block down for block sizes that are not multiples of 32.
