# Lesson: the life of a load

The first half of this course gave you the rules of thumb: coalesce your loads, avoid bank conflicts, tile into shared
memory. This track opens the box. Once you know what the memory system does with one instruction of one warp, you can
predict the cost of an access pattern before you run it, and you can read the memory section of a profile like a
sentence.

### One instruction, one request

A load in your kernel is executed by a whole warp at once. The SM collects the (up to) 32 addresses and turns them into
one **request** for a set of **sectors**. A sector is 32 bytes; four sectors make a 128-byte cache line. Everything
below the SM (L1, L2, HBM) moves whole sectors, never single floats.

```mermaid
flowchart TB
  W["Warp: 32 addresses"] --> R["Request: distinct 32-byte sectors"]
  R --> L1["L1 (per SM, shares SRAM with shared memory)"]
  L1 -- miss --> L2["L2 (one for the whole GPU, tens of MB)"]
  L2 -- miss --> HBM["HBM / GDDR / LPDDR"]
  HBM --> L2 --> L1 --> W
```

Three numbers describe the request, and Nsight Compute reports all three:

- **Sectors per request.** A warp reading 32 consecutive floats needs 128 bytes: 4 sectors. The same warp reading
  with a stride of 8 floats needs 32 sectors, and uses 4 of every 32 bytes it moved.
- **Hit rate.** A sector found in L1 costs tens of cycles, in L2 a couple of hundred, in HBM several hundred, and HBM
  bandwidth is shared by every SM.
- **Bytes per second** against the memory's bandwidth: the ceiling for any memory-bound kernel.

```widget
coalescing bytes=4 stride=1 offset=0
```

Set the offset to 1 float: the same 128 bytes now straddle 5 sectors. That is the cost of **misalignment**, and it is
why allocators return 256-byte-aligned pointers and why you keep row lengths a multiple of 32 bytes when you can
(`cudaMallocPitch` does this for 2D arrays).

### Wider loads

A thread that needs four consecutive floats can ask for them in one 16-byte load:

```cuda
// requires (in + 4 * i) to be 16-byte aligned
float4 v = reinterpret_cast<const float4*>(in)[i];
```

The warp then requests 512 bytes (16 sectors) with one instruction instead of four. The sectors are the same; what you
save is instructions, address arithmetic and request slots in the SM's load queue, and that is often worth 10 to 30% on
a memory-bound kernel. The price is the alignment requirement and a scalar loop for the tail. If the pointer is not
16-byte aligned the load is undefined behaviour in C++ and, in practice, slower or wrong.

Two smaller habits help the compiler: mark pointers `__restrict__` so that it may keep loaded values in registers
across a store, and prefer 32-bit `int` indices (signed overflow is undefined, so the compiler may strength-reduce
`a[i * stride + j]`; with `unsigned` it must preserve wrap-around).

### The caches

- **L1** is per SM and is carved from the same SRAM as shared memory: the more shared memory your blocks reserve, the
  less L1 is left. It is not a CPU-style cache that you can count on for reuse across blocks.
- **L2** is shared by all SMs: 40 MB on A100 and 50 MB on H100. A working set that fits in L2 is
  re-read at L2 speed, which is several times HBM bandwidth. This is the reason for *grouped tile order* in a GEMM: neighbouring
  blocks reuse the same tiles of A or B while they are still in L2.
- Atomics on global memory are resolved in L2.

A cache has **sets** and **ways**. An address picks one set (`line % sets`); the line may sit in any way of that set;
when the set is full, the least recently used line leaves. Power-of-two strides that are a multiple of the number of
sets all land in one set and evict each other even though the cache is nearly empty. You will simulate this in an
exercise below.

### Bank conflicts, exactly

Shared memory has 32 banks, and bank `k % 32` holds 4-byte word `k`. The rule from the earlier track generalizes to
any element size:

> In one pass, each bank serves **one word**. A warp's access takes as many passes as the largest number of *distinct*
> words that any single bank is asked for.

Consequences that surprise people:

| Access by the 32 lanes | Words touched | Passes |
|---|---|---|
| `float s[32]`, lane `i` reads `s[i]` | 32 words, one per bank | 1 |
| `char s[32]`, lane `i` reads `s[i]` | 8 words (4 lanes share each word) | 1 |
| `double s[32]`, lane `i` reads `s[i]` | 64 words, two per bank | 2 |
| `float s[32][32]`, lane `i` reads `s[i][5]` | 32 words, all in bank 5 | 32 |
| every lane reads `s[7]` | 1 word (broadcast) | 1 |

```widget
bank-conflicts stride=32 offset=0
```

### Padding or swizzling

Two layouts make a column of a 32-wide tile conflict-free:

- **Padding**: declare `tile[32][33]`. Element `(r, c)` lives in word `33r + c`, bank `(r + c) % 32`. Costs one word
  per row, and the row length is no longer a power of two.
- **XOR swizzle**: keep 32 words per row, but store element `(r, c)` in column `c ^ r` of its row. Its bank is
  `c ^ (r % 32)`. A row is a permutation of itself, so rows stay conflict-free, and a column visits 32 different banks.

Neither is free of weak spots. Read the main diagonal `(i, i)` from each layout: plain storage is conflict-free
(`33i`), padding gives a 2-way conflict (`34i`), and the XOR swizzle puts every lane in bank 0. **A layout is tuned for
the accesses the kernel makes**, nothing more.

Swizzling matters on Hopper and Blackwell because the TMA unit writes tiles and the Tensor Core instruction reads them
straight from shared memory in a fixed pattern, so there is no place for padding. TMA's swizzle modes (32, 64 and 128
bytes) apply the same idea to 16-byte chunks: in the 128-byte mode, chunk `j` (0 to 7) of 128-byte row `r` is stored at
chunk `j ^ (r % 8)`. CuTe writes it as `Swizzle<3, 4, 3>`: three bits, starting at bit 4 of the offset, XORed with
the three bits that sit 3 positions higher.

### Asynchronous copies and pipelines

Until Ampere, filling a shared-memory tile went global → register → shared, and the thread was stalled while it
waited. `cp.async` (C++: `cuda::memcpy_async` with a `cuda::pipeline`, or the `__pipeline_memcpy_async` primitives)
copies global → shared **without passing through a register and without blocking the thread**. A kernel can then keep
several tiles in flight:

```cuda
// Ampere-style two-stage GEMM loop, schematic
load_async(stage 0, k = 0);  commit();
for (k = 0; k < K; k += BK) {
    if (k + BK < K) { load_async(stage (k/BK + 1) % 2, k + BK);  commit(); }   // prefetch the next tile
    wait_for(stage (k/BK) % 2);  __syncthreads();
    mma(stage (k/BK) % 2);                                                    // math overlaps the prefetch
    __syncthreads();                                                          // before that stage is refilled
}
```

With one stage, load and math alternate and the time per tile is `load + math`. With two or more stages the loop runs
at `max(load, math)` per tile: the slower of the two sets the pace and the other hides behind it. More stages do not
raise the steady rate; they absorb jitter in memory latency, at the price of shared memory (and so of occupancy).
Hopper replaces `cp.async` by TMA and `__syncthreads()` by mbarriers, but the ring of stages is the same; the Hopper
track comes back to it.

### Where to go next
- CUDA kernels lab: [transpose](#/gym/gpu/transpose) (try padding and swizzling), [matmul](#/gym/gpu/matmul) (add a second
  stage with `cp.async`).
- The Programming Guide's section on *asynchronous data copies*, and the *Memory Workload Analysis* section of Nsight
  Compute.
