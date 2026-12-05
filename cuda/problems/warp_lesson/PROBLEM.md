# Lesson: programming one warp

A warp is the one place in CUDA where threads can talk to each other for free. Its 32 lanes execute the same
instruction, so the hardware can let a lane read another lane's **register** in a single instruction: no shared memory,
no barrier, no bank conflicts. Fast reductions, scans, compaction, small sorts and hash-table inserts are all built
from a handful of warp-level intrinsics.

### Masks and the `_sync` suffix

Every warp intrinsic takes a 32-bit **mask** of the lanes that take part, and its name ends in `_sync`. Both exist
because of a change made in Volta: *independent thread scheduling*. After a branch, the lanes of a warp are no
longer guaranteed to run in lockstep; the scheduler may interleave the two sides of the branch. The mask tells the
hardware which lanes to wait for, and the instruction executes when all of them have arrived.

Three rules follow, and breaking any of them is undefined behaviour (in practice: garbage or a hang):

1. A lane that calls the intrinsic must be in its own mask.
2. Every lane named in the mask must execute the same intrinsic with the same mask (unless it has exited).
3. A lane only gets a meaningful value from a source lane that is in the mask.

```cuda
// WRONG: lanes with x <= 0 are named in the mask but never arrive
if (x > 0) total = warp_sum(x);                       // warp_sum uses mask 0xffffffff

// RIGHT: every lane takes part; inactive lanes contribute the identity
total = warp_sum(x > 0 ? x : 0.0f);
```

`__activemask()` returns the lanes that happen to be executing together right now. It is not a statement about which
lanes took the branch, and using it as the mask of a shuffle after a branch is a classic bug. If only some lanes
should take part, compute the mask from data: `unsigned m = __ballot_sync(0xffffffff, x > 0);` *before* the branch.

```widget
divergence cond=data then=4 else=2
```

### The intrinsics

| Intrinsic | What each lane gets |
|---|---|
| `__shfl_sync(m, v, src)` | `v` of lane `src` |
| `__shfl_up_sync(m, v, d)` | `v` of lane `i − d`; lanes `i < d` get their own `v` back |
| `__shfl_down_sync(m, v, d)` | `v` of lane `i + d`; lanes `i + d > 31` get their own `v` back |
| `__shfl_xor_sync(m, v, x)` | `v` of lane `i ^ x` |
| `__ballot_sync(m, pred)` | a 32-bit mask: bit `j` is set if lane `j`'s `pred` is non-zero |
| `__any_sync`, `__all_sync` | whether any lane's (every lane's) `pred` is non-zero |
| `__match_any_sync(m, v)` | the mask of lanes whose `v` equals this lane's `v` |
| `__match_all_sync(m, v, &p)` | `m` if all lanes hold the same `v`, else 0 |
| `__reduce_add_sync(m, v)` and `min`, `max`, `and`, `or`, `xor` | the reduction of `v` over the warp (integers, Ampere and later) |

Shuffles move 4- or 8-byte values. The bit tricks that go with ballots are single instructions too: `__popc(m)` counts
set bits, `__ffs(m)` gives the position of the lowest set bit plus one, `__clz(m)` counts leading zeros.

### Four patterns worth knowing by heart

**Reduce.** `v += __shfl_down_sync(full, v, 16)`, then 8, 4, 2, 1: lane 0 holds the sum. With `__shfl_xor_sync` every
lane holds it (a butterfly), which saves the broadcast when all lanes need the result, as in a row softmax.

**Scan.** `for d in 1, 2, 4, 8, 16: t = __shfl_up_sync(full, v, d); if (lane >= d) v += t;` is Hillis–Steele in
five instructions: lane `i` ends with the sum of lanes 0 to `i`.

**Compact.** To keep the lanes that pass a test, each kept lane needs its output slot: the number of kept lanes below
it. One ballot and one population count give it, with no scan at all:

```cuda
unsigned keep = __ballot_sync(0xffffffff, pred);
if (pred) out[base + __popc(keep & ((1u << lane) - 1))] = v;     // rank among the kept lanes
// the warp advances base by __popc(keep)
```

**Group equal keys.** When several lanes of a warp want to update the same hash bucket or histogram bin,
`__match_any_sync` finds the lanes with the same key. The lowest lane of each group (the *leader*,
`__ffs(mask) - 1`) performs one `atomicAdd` of `__popc(mask)` for the whole group: fewer atomics, and no contention
inside the warp.

### Sorting 32 values in registers

A **bitonic sorting network** sorts with a fixed sequence of compare-exchange steps, so it has no data-dependent
branches and suits a warp well. For 32 lanes it takes 15 steps. In each step every lane exchanges with the partner
`lane ^ j`, and keeps the smaller or the larger of the two values:

```cuda
for (int k = 2; k <= 32; k *= 2)                 // sorted runs of length k, alternating direction
    for (int j = k / 2; j > 0; j /= 2) {
        float p = __shfl_xor_sync(0xffffffff, v, j);
        bool lower = (lane & j) == 0;            // am I the lower lane of the pair?
        bool ascending = (lane & k) == 0;        // direction of my run
        v = (lower == ascending) ? fminf(v, p) : fmaxf(v, p);
    }
```

Stage `k` merges bitonic sequences of length `k` into sorted runs; neighbouring runs are sorted in opposite directions
so that together they form the bitonic input of the next stage. This is the base case of GPU sample sorts and of
top-k for small `k`: sort 32 candidates in registers, then merge.

### Cooperative groups

The raw intrinsics are easy to get wrong (masks, lane arithmetic, which barrier). **Cooperative groups**
(`#include <cooperative_groups.h>`) give the same operations types and names:

```cuda
namespace cg = cooperative_groups;

__device__ float block_sum(float v, float* partials /* shared, one per warp */) {
    cg::thread_block block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);              // my warp, as a group
    v = cg::reduce(warp, v, cg::plus<float>());              // shuffles underneath
    if (warp.thread_rank() == 0) partials[warp.meta_group_rank()] = v;
    block.sync();                                            // __syncthreads()
    if (warp.meta_group_rank() == 0) {                       // first warp reduces the partials
        v = warp.thread_rank() < warp.meta_group_size() ? partials[warp.thread_rank()] : 0.0f;
        v = cg::reduce(warp, v, cg::plus<float>());
    }
    return v;                                                // valid in the first warp
}
```

| Group | Threads in it | Typical use |
|---|---|---|
| `cg::this_thread_block()` | the block | `sync()` instead of `__syncthreads()` |
| `cg::tiled_partition<N>(g)` | tiles of `N` = 2, 4, …, 32 consecutive threads | warp and sub-warp reductions |
| `cg::coalesced_threads()` | the lanes that are active together right now | code inside a divergent branch |
| `cg::labeled_partition(g, label)` | the threads of `g` with the same label | grouping by key (uses `match_any`) |
| `cg::this_grid()` | every thread of the launch | grid-wide `sync()`; needs `cudaLaunchCooperativeKernel` and a grid that fits on the GPU at once |
| `cg::this_cluster()` | a Hopper thread block cluster | `sync()` across neighbouring blocks, distributed shared memory |

Every group has `size()`, `thread_rank()` and `sync()`; warp-sized groups add `shfl_down`, `ballot`, `match_any` and
friends with the mask filled in for you, and `<cooperative_groups/reduce.h>` and `<cooperative_groups/scan.h>` provide
`cg::reduce`, `cg::inclusive_scan` and `cg::exclusive_scan`. Library code should take a group as a parameter: the
signature then says which threads must call it together, which the raw intrinsics leave to a comment.

### Where to go next
- **In the lab:** the CUDA kernels lab has a track beside this one, "Deep dive: warp-level programming": [Sparse matvec (CSR)](#/gym/gpu/spmv_csr).
- CUDA kernels lab: [reduction](#/gym/gpu/reduction), [row softmax](#/gym/gpu/row_softmax) and [top-k](#/gym/gpu/top_k):
  write each with shuffles, then with `cg::reduce`, and compare the generated code.
- The Programming Guide's chapter on *Cooperative Groups*, and the NVIDIA blog post *Using CUDA Warp-Level Primitives*.
