# Lesson: from a profile to a fix

The performance track gave you the loop: predict with the roofline, measure, fix the top bottleneck, repeat. This
lesson is the field guide for the middle step. A profile is only useful if you can turn each of its numbers into a
statement about your code, and that is a skill you can learn in an afternoon.

### Measure the right thing

Most wrong conclusions come from wrong measurements, not wrong analysis.

- **Warm up.** The first call pays for context creation, lazy allocation, JIT compilation (Triton, `torch.compile`),
  cuDNN's algorithm search and cold caches. Run the kernel a few times before timing.
- **Time on the GPU's clock.** A launch returns when the work is *enqueued*. Either bracket the runs with
  `cudaEventRecord` and read `cudaEventElapsedTime`, or synchronize before reading a host clock, both before and after.
- **Repeat and summarize.** Report the median (or the minimum, for a quiet machine) of many runs; a mean is dragged by
  the one run during which something else happened.
- **Use realistic sizes.** A kernel that fits in L2 behaves differently from one that streams from HBM.
- **Compare with the bound**, not only with the previous version: "2× faster" means little if you are still at 15% of
  the bandwidth.

### Two tools, two questions

**Nsight Systems** (`nsys`) answers *where does the time go?* It draws a timeline of CPU threads, CUDA API calls,
kernels and copies. Look for gaps between kernels (launch-bound or the host is busy), copies that do not overlap with
compute, and unexpected synchronization.

**Nsight Compute** (`ncu`) answers *why is this kernel slow?* It replays one kernel several times with different
hardware counters. Its durations are not wall-clock truths (profiling has overhead), but its ratios are what you need.

### Reading an Nsight Compute report

| Section | What it tells you | What to look for |
|---|---|---|
| **GPU Speed of Light** | compute throughput and memory throughput, as a percentage of the hardware's peak | Memory near 100%: memory-bound, done unless you move fewer bytes. Compute near 100%: compute-bound. **Both low: latency-bound**, the interesting case |
| **Launch statistics** | grid and block size, registers per thread, shared memory | a grid too small to fill the GPU; unexpectedly many registers |
| **Occupancy** | theoretical and achieved active warps per SM, and the limiter | achieved far below theoretical: too few blocks, or blocks finishing at different times |
| **Memory workload** | L1 and L2 hit rates, sectors per request, shared-memory bank conflicts, DRAM bytes | sectors per request above the ideal (4 for a warp of floats); a non-zero bank-conflict count |
| **Scheduler statistics** | per cycle and scheduler: warps active, eligible, issued | **eligible below 1**: most of the time no warp can run; more warps or less latency would help |
| **Warp state statistics** | why warps were not issued: the stall reasons | see below |
| **Source** | counters per source line and per SASS instruction (compile with `-lineinfo`) | the hot instructions, and what the compiler really generated |

The **stall reasons** you will meet most:

| Stall reason | The warp is waiting for | Usual cause |
|---|---|---|
| Long scoreboard | a global, local or texture memory operation | memory latency: uncoalesced loads, cache misses, **register spills** to local memory, or simply a memory-bound kernel |
| Short scoreboard | a shared-memory operation or a slow arithmetic unit | bank conflicts; heavy use of division, `sqrt`, transcendental functions |
| Barrier | other warps at a `__syncthreads()` | too many barriers, unbalanced work between warps |
| Memory throttle | room in the memory pipeline | too many loads or stores issued at once: widen them (`float4`) or spread them |
| Branch resolving | a branch target | divergent, branchy inner loops |
| No instruction | the instruction fetch after a jump | very short loops, many calls |
| Not selected | nothing: the warp was ready | this is what a healthy compute-bound kernel shows |

A reading always combines sections. *Long scoreboard* at 95% of peak memory throughput means you are finished.
*Long scoreboard* at 20% of peak with 32 sectors per request means the loads are scattered. *Long scoreboard* with
`LDL` instructions in the hot loop means the compiler spilled.

### Registers, spills and occupancy

Registers per thread are decided by the compiler; `nvcc -Xptxas -v` prints them. The SM's 65,536 registers divided by
registers per thread bound the resident threads: 32 registers allow the full 2,048 threads, 64 allow half.

```widget
occupancy arch=h100 threads=256 regs=64 smem=48
```

You can push the compiler with `--maxrregcount=N` (per file) or `__launch_bounds__(maxThreadsPerBlock,
minBlocksPerMultiprocessor)` (per kernel). If the kernel needs more live values than you allow, the compiler **spills**
them to *local memory*, which is ordinary global memory behind L1. A spill in the inner loop can cost far more than
the occupancy gained.

And occupancy is a means, not the goal. What a latency-bound kernel needs is **enough independent work in flight**.
Four warps with one load each, or one warp whose threads each issue four independent loads before using any of them,
hide the same latency; the second needs a quarter of the warps and fewer barriers. Compute-bound kernels (a GEMM with
128 accumulator registers per thread) run best at low occupancy. So treat block size, registers and unrolling as
parameters to **sweep and measure**, not to maximize.

### Traps in ordinary-looking code

- **Accidental doubles.** `y = 0.5 * x + 1.0` with `float x` is computed in double precision: `0.5` is a `double`
  literal. Write `0.5f`, and `sqrtf`, `expf`, `fabsf`. FP64 runs at half the FP32 rate on
  data-center GPUs and at a small fraction of it on consumer GPUs.
- **Integer division and modulo** by a value the compiler does not know take tens of cycles. Prefer shifts and
  masks for powers of two, or hoist the division out of the loop.
- **64-bit indices** double the cost of address arithmetic; use `int` unless the array really needs more.
- **Aliasing.** Without `__restrict__` the compiler must reload `a[i]` after every store through another pointer.
- **Branches in inner loops** on data: prefer `fminf`, `fmaxf` and conditional selects, which do not diverge.
- **Fast math.** FMA contraction is on by default and changes results in the last bit relative to a CPU. The
  `--use_fast_math` flag also uses faster, less exact division and square root and treats denormals as zero. Know
  which one your reference used before you call a difference a bug.

### A little SASS goes a long way

The *Source* view shows SASS, the GPU's machine code. You do not need to write it, only to recognize a dozen mnemonics:

| SASS | Meaning | A surprise if you see it… |
|---|---|---|
| `LDG`, `STG` | global load, store | more often per iteration than your source suggests (aliasing) |
| `LDS`, `STS` | shared-memory load, store | |
| `LDL`, `STL` | **local** memory load, store | in a hot loop: register spills or a local array |
| `FFMA`, `FMUL`, `FADD` | FP32 arithmetic | |
| `DFMA`, `DMUL`, `DADD`, `F2F` | FP64 arithmetic, float/double conversion | in a float kernel: a double literal |
| `HMMA` | Tensor Core multiply-accumulate | missing from a "Tensor Core" kernel |
| `SHFL`, `VOTE` | warp shuffle, ballot | |
| `BAR` | block barrier | inside the innermost loop |
| `ATOM`, `ATOMG`, `ATOMS` | atomics | |

Ten minutes with the hot loop's SASS often settles what an hour of guessing would not.

### Where to go next
- Every CUDA kernels lab benchmark reports time against the bandwidth and FLOP bounds. Pick the solution of yours that is
  furthest from its bound, profile it with `ncu --set full`, and name the stall reason before you change anything.
- The Nsight Compute documentation's *Profiling Guide* defines every metric used above.
