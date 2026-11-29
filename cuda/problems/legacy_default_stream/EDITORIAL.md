#### Idea
One pass with three pieces of state. A stream-0 operation is a wall across all queues: it starts at the latest finish
time so far and everything behind it starts after it.

#### What the tests show
The sixth and seventh tests do the same work. With a default-stream call between the jobs the three 8-unit jobs run
one after another (26); with the same calls moved to the end they overlap (10). In real code those calls are a
blocking `cudaMemcpy`, a library routine called without a stream argument, or a debug print.

#### Finding it in practice
Nsight Systems shows it as kernels on different streams that never overlap, with a short default-stream operation
between them. Fixes: pass the stream everywhere, create streams with `cudaStreamNonBlocking`, or use per-thread
default streams.

#### Pitfalls
- Rule 2 looks at everything enqueued earlier, not only at operations that are still running at enqueue time: in
  this model all enqueues happen at time 0.
