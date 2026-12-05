# Lesson: everything is a queue

A perfectly tuned kernel can still sit idle most of the time, waiting for the host to launch it, for a copy to finish,
or for another process's turn. This track is about the part of CUDA that runs on the CPU: the queues that feed the
GPU. For inference with many small kernels, and for anything with several GPUs, this is where the time goes.

### Streams order work; they do not create it

A kernel launch does not run the kernel. It appends the launch to a **stream**, a first-in first-out queue, and
returns within microseconds. Work in one stream runs in order. Work in *different* streams has no order, so the driver
may overlap it: a host-to-device copy, a kernel and a device-to-host copy can all be in progress at once, because they
use different engines.

```widget
streams chunks=4 engines=2 h2d=8 kernel=8 d2h=8
```

Two kernels from two streams can also run at the same time, if the first one leaves SMs free. Do not design around
that: a kernel that fills the GPU leaves nothing to share, and concurrent kernels compete for the same memory
bandwidth. Streams pay off for **copy/compute overlap** and for **many small independent jobs**.

### The legacy default stream synchronizes everything

Code that never mentions a stream uses stream 0, the *legacy default stream*, and it has a special rule:

> An operation on the legacy default stream starts only after everything enqueued before it, on **any** stream, has
> finished; and nothing enqueued after it, on any stream, starts until it has finished.

One stray call on stream 0 (a `cudaMemcpy`, a library call with a default argument, a `thrust` algorithm without an
execution policy) therefore serializes a carefully overlapped pipeline. Three ways out: pass streams explicitly
everywhere; create streams with `cudaStreamNonBlocking`, which exempts them from this rule; or compile with
`--default-stream per-thread`, which makes the default stream an ordinary one.

### Events: dependencies between streams

`cudaEventRecord(e, a)` puts a marker in stream `a`. `cudaStreamWaitEvent(b, e)` makes everything enqueued later in
stream `b` wait for that marker, **without blocking the host**. That is how you express "this kernel needs that copy"
across streams. Events are also the right clock: `cudaEventElapsedTime(&ms, start, stop)` measures on the GPU's
timeline, where a host timer would measure the time to *enqueue*.

Host-blocking calls are `cudaStreamSynchronize`, `cudaEventSynchronize` and `cudaDeviceSynchronize`. In PyTorch,
`.item()`, `.cpu()`, printing a tensor and `torch.cuda.synchronize()` do the same. Each one is a point where the CPU
stops preparing future work.

### Pinned memory

`cudaMemcpyAsync` from ordinary (pageable) host memory is not really asynchronous: the driver first copies the data
into an internal pinned staging buffer, which blocks the caller. From **page-locked** memory (`cudaMallocHost`,
`cudaHostRegister`; `pin_memory=True` and `non_blocking=True` in PyTorch) the GPU reads the pages directly by DMA, the
call returns immediately, and the transfer is also faster. Pinning is not free: allocation is slow and the pages can
never be swapped, so pin buffers once and reuse them.

### Launch overhead and CUDA Graphs

Each launch costs the CPU a few microseconds (argument marshalling, driver locks, a doorbell to the GPU), and each
framework op adds its own dispatch on top. A kernel that runs for 2 ms does not care. A decode step of a small model is
hundreds of kernels of a few microseconds each: the GPU finishes each one before the CPU can submit the next, and
utilization is poor **even though no kernel is slow**.

A **CUDA Graph** submits a whole DAG of kernels and copies with one call:

```cuda
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
step(stream);                           // the usual launches: recorded, not executed
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&exec, graph, 0);  // once: validate, optimize, pre-build the launch
for (;;) cudaGraphLaunch(exec, stream); // each step: one cheap call
```

The driver knows the whole graph in advance, so it also removes per-launch setup on the GPU side and can run
independent branches concurrently. The price is that the graph is **static**: same kernels, same shapes, same
pointers, no host control flow that depends on results (individual node parameters can be updated between launches).
In PyTorch this is `torch.cuda.CUDAGraph` or `torch.compile(mode="reduce-overhead")`; serving stacks capture one graph
per batch-size bucket.

### Sharing one GPU between processes

| Mode | How processes share | Isolation | Use |
|---|---|---|---|
| Time slicing (default) | contexts take turns; only one runs at a time | full, but no overlap | development |
| **MPS** (Multi-Process Service) | one server context; kernels of several processes run concurrently | limited (shared failure domain) | many small inference or MPI jobs |
| **MIG** (Multi-Instance GPU) | the GPU is partitioned into instances with their own SMs, memory and cache | hardware-level | multi-tenant serving |

Without MPS, two processes that each use 30% of a GPU do not add up to 60%: they alternate, and each context switch
has a cost.

### Several GPUs

Every device has its own context, memory and streams; nothing is shared implicitly. Data moves by **peer-to-peer
copies** (`cudaMemcpyPeerAsync`) over NVLink or PCIe, or over the network between machines. The communication pattern
you will meet everywhere in training is the **all-reduce**: every GPU ends with the sum of a vector that each
GPU holds a copy of (gradients). The bandwidth-optimal version on a ring of `P` GPUs splits the vector into `P` chunks:

1. **Reduce-scatter**, `P − 1` steps: each GPU sends one chunk to its right neighbour, which adds it to its own copy.
   The chunk a GPU forwards next is the one it has just accumulated. Afterwards each GPU holds the complete sum of one
   chunk.
2. **All-gather**, `P − 1` steps: the complete chunks travel round the ring, overwriting.

Each GPU sends `2 (P − 1) / P` times the vector size, almost independent of `P`, and all links are busy all the
time. NCCL implements this (and trees, which have lower latency for small messages). Tensor-parallel inference pays one
all-reduce per layer, which is why link bandwidth, not GPU count, bounds its scaling.

### Unified memory, briefly

`cudaMallocManaged` gives one pointer valid on host and device; pages migrate on first touch, with a page fault each
time. It is convenient and can be fast if you tell the driver what you will do (`cudaMemPrefetchAsync`,
`cudaMemAdvise`), and it is the easy way to oversubscribe GPU memory. A kernel that faults page by page runs orders
of magnitude below its roofline.

### Where to go next
- Profile one of your CUDA kernels lab solutions under Nsight Systems and look at the gaps between kernels on the timeline.
- The Programming Guide's sections on *asynchronous concurrent execution*, *CUDA Graphs* and *multi-device systems*;
  the NCCL documentation.
