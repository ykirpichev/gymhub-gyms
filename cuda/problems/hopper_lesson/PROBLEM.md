# Lesson: how a Hopper kernel is put together

The architecture track listed what Hopper and Blackwell added. This lesson shows how the pieces lock together in a
real kernel, in enough detail that you can read the source of CUTLASS, FlashAttention-3 or a GEMM worklog and follow
every line. The story has one theme: **the Tensor Cores became so fast that the kernel's job is to keep them fed**,
and each feature removes one reason for them to wait.

### mbarrier: a barrier that counts bytes

`__syncthreads()` waits for threads. An asynchronous copy is not a thread, so Hopper adds a new object, the
**mbarrier**: 8 bytes in shared memory that hold

- a **phase** (only its lowest bit matters to waiters),
- a **pending arrival count**, reset to its initial value at the start of each phase,
- a **pending transaction count**: bytes that asynchronous copies still owe.

Threads `arrive` (pending arrivals go down by one). A thread that starts a TMA copy first tells the barrier to
`expect_tx(bytes)`; when the hardware finishes the copy it subtracts the bytes it delivered. **The phase completes
when both counts are zero**: the phase bit flips and the arrival count is reset. A waiter calls
`try_wait(parity)` with the parity of the phase it is waiting for, and gets true once that phase has completed.

| Step | Pending arrivals | Pending bytes | Phase |
|---|---|---|---|
| `init(1)` | 1 | 0 | 0 |
| producer: `expect_tx(8192)` then `arrive` | 0 | 8192 | 0 |
| TMA delivers 4096 bytes of A | 0 | 4096 | 0 |
| TMA delivers 4096 bytes of B | 0 → 1 | 0 | **1**: consumers waiting on parity 0 wake up |

Because the waiter names a parity, it must track which phase each stage is in. Waiting with a stale parity returns
immediately (the phase "has completed" long ago) and the consumer reads a half-filled tile: the classic Hopper bug.
In C++ the same object is `cuda::barrier` from libcu++; in CUTLASS it is wrapped by the pipeline classes.

### TMA: one thread moves a tile

The host describes a tensor once with `cuTensorMapEncodeTiled`: element type, rank (up to 5), global shape and
strides, the **box** (the tile to copy), the swizzle mode, and what to fill out-of-bounds elements with. The 128-byte
descriptor is passed to the kernel. In the kernel, **one thread** issues `cp.async.bulk.tensor` with the descriptor,
the tile's coordinates, the shared-memory destination and an mbarrier. The TMA unit does the address arithmetic for
every element, handles the edges of the tensor, applies the swizzle, and reports completion in bytes on the barrier.

What this buys: the other 127 threads of a warpgroup issue no load instructions at all; no registers are used as
temporaries; and loads no longer compete with the MMAs for the SM's issue slots.

### wgmma: asynchronous MMAs from shared memory

`wgmma.mma_async` is issued by a **warpgroup**: four consecutive warps, 128 threads. Its shapes are
`m64 n{8, 16, …, 256} k16` for 16-bit operands (`k32` for 8-bit, `k8` for TF32). Operand B always comes from shared
memory, and A usually does too; each is named by a 64-bit **descriptor** that encodes the address, the tile's strides
and the swizzle mode, so the layout TMA wrote must match the one `wgmma` reads. Only the accumulator lives in
registers: an `m64 n256` FP32 accumulator is 16,384 values over 128 threads, **128 registers per thread**.

The instruction is asynchronous. `wgmma.commit_group` closes a batch of MMAs, and `wgmma.wait_group N` waits until at
most `N` batches are still running; the accumulator registers may not be touched in between. A kernel issues the MMAs
for the whole K step of a stage, commits, and waits one stage later, so that consecutive MMAs overlap in the Tensor
Core pipeline.

### Warp specialization

With copies issued by one thread and MMAs issued by warpgroups, the block's warps take **roles**:

```cuda
// schematic of a Hopper GEMM block: 1 producer warpgroup, 2 consumer warpgroups, S stages
if (warpgroup == PRODUCER) {
    setmaxnreg_dec(40);                                   // give registers away
    for (int k = 0; k < k_tiles; k++) {
        int s = k % S;
        wait(empty[s], parity_of(empty, k));              // consumers are done with this stage
        expect_tx(full[s], bytes_A + bytes_B);
        tma_load(tmap_A, coords_A(k), smem_A[s], full[s]);
        tma_load(tmap_B, coords_B(k), smem_B[s], full[s]);
    }
} else {
    setmaxnreg_inc(232);                                  // room for the accumulators
    for (int k = 0; k < k_tiles; k++) {
        int s = k % S;
        wait(full[s], parity_of(full, k));                // the bytes have arrived
        wgmma(acc, desc(smem_A[s]), desc(smem_B[s]));     // asynchronous
        wgmma_commit_group();  wgmma_wait_group(1);       // keep one batch in flight
        arrive(empty[s]);                                 // hand the stage back
    }
    wgmma_wait_group(0);
    epilogue(acc);                                        // convert, fuse, store C
}
```

Two rings of barriers, `full[s]` and `empty[s]`, pass each stage back and forth; nobody calls `__syncthreads()` in the
main loop. The numbers 40 and 232 are not magic. A block of 384 threads compiled for 168 registers per thread owns
64,512 of the SM's 65,536 registers. The producer needs few, so `setmaxnreg` lowers its 128 threads to 40 and raises
the 256 consumer threads to 232, which uses exactly the same total and makes room for 128 accumulator registers plus
working space.

### Clusters and multicast

A **thread block cluster** (`__cluster_dims__(2, 1, 1)` on the kernel, or a launch attribute) is a group of blocks
that are scheduled together on neighbouring SMs. Two things become possible:

- **Multicast**: a TMA load can deliver the same tile to the shared memory of several blocks of the cluster at once.
  Two blocks that sit side by side in C need the same tile of A at every K step; with multicast it is fetched from L2
  once.
- **Distributed shared memory**: a block can read, write and run atomics on another cluster member's shared memory, and
  mbarriers work across the cluster. Reductions and histograms can then span several blocks without going through
  global memory.

### Blackwell: the accumulator leaves the registers

Blackwell's data-center Tensor Core instruction, `tcgen05.mma`, changes the picture again:

- It is issued by **a single thread**. A and B come from shared memory by descriptor, as on Hopper.
- The accumulator lives in **Tensor Memory (TMEM)**, a dedicated store on each SM that is addressed in columns and
  allocated explicitly (`tcgen05.alloc`, `tcgen05.dealloc`). Only `tcgen05` instructions can touch it.
- Completion is signalled on an mbarrier (`tcgen05.commit`), like a TMA load.
- The epilogue copies the accumulator into registers with `tcgen05.ld`, a piece at a time, then converts and stores.
- Two blocks of a cluster can issue one MMA together across **two SMs**, doubling M to 256.
- The block-scaled formats (MXFP8, MXFP4, NVFP4) are native: the scale factors are placed in Tensor Memory next to the
  accumulator and applied by the hardware.

Since accumulators no longer occupy registers, a block can hold several of them in TMEM, and the **epilogue of
one output tile overlaps the MMAs of the next**. A Blackwell kernel therefore has more roles (TMA warp, MMA warp,
epilogue warps, often a scheduler warp) connected by more barriers, and it is usually *persistent*: each block loops
over many output tiles handed out by a tile scheduler, without relaunching.

### Block-scaled FP4, concretely

FP4 E2M1 can represent only ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}. A block of values shares a scale, and each value is stored
as the nearest of those 15 numbers after dividing by the scale.

```widget
block-scale outlier=20 scheme=mxfp4
```

- **MXFP4**: blocks of 32 values, scale a power of two (8 bits, E8M0). The scale is `2^(e − 2)` where `2^e` is the
  largest power of two not above the block's largest magnitude; anything that still exceeds 6 after scaling saturates.
- **NVFP4**: blocks of 16 values, scale stored in FP8 E4M3 (so it can be close to `amax / 6`, not only a power of two),
  plus one FP32 scale per tensor to position the E4M3 scales.

A finer scale and a smaller block both mean less of the tiny grid is wasted, which is why NVFP4 holds accuracy better
at the cost of more scale bytes (0.5 extra bits per value against 0.25).

### How people actually write these kernels

Almost nobody writes this PTX inline. The practical routes are CUTLASS and CuTe in C++ (the pipeline, TMA, MMA and
epilogue are building blocks), the CuTe DSL in Python, ThunderKittens' tile abstractions, or reading and modifying an
existing kernel. What you need from this lesson is the ability to read them, to choose tile, stage and cluster sizes,
and to recognize in a profile which of the actors is waiting.

### Where to go next
- [Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) builds
  the kernel above step by step with inline PTX.
- CUTLASS's `examples/cute/tutorial` has Hopper `wgmma` + TMA and Blackwell `tcgen05` GEMMs in a few hundred lines
  each.
- The PTX manual's sections on `mbarrier`, `cp.async.bulk`, `wgmma` and `tcgen05` are the specification.
