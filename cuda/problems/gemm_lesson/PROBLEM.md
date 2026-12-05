# Lesson: anatomy of a fast GEMM

Matrix multiply is where a transformer spends its time, and it is the kernel in which every idea of this course shows
up at once. The earlier tracks showed the tiled multiply and the ladder of optimizations. This lesson explains *why*
each rung works with one quantity, **loads per multiply-add**, and then goes down to what a Tensor Core
instruction expects from each lane of a warp.

### Reuse at three levels

`C[M×N] += A[M×K] × B[K×N]` performs `M·N·K` multiply-adds (FMAs). Each one needs an element of A and an element of B.
What changes from a slow kernel to a fast one is where those two elements come from.

| Level | Tile | Loads per FMA from the level below |
|---|---|---|
| Naive: every FMA loads from global memory | none | 2 |
| **Block tile** `BM × BN × BK` in shared memory | per K step a block loads `BM·BK + BK·BN` elements for `BM·BN·BK` FMAs | `1/BN + 1/BM` from global |
| **Thread tile** `TM × TN` in registers | per `k` a thread loads `TM + TN` values for `TM·TN` FMAs | `1/TN + 1/TM` from shared |
| **Tensor Core tile** `m × n × k` | one instruction per warp or warpgroup does `m·n·k` FMAs | operands arrive as whole fragments |

With a 128 × 128 block tile, a global load feeds 64 FMAs: the kernel's arithmetic intensity is finally far to the
right of the ridge point. With an 8 × 8 thread tile, a shared-memory load feeds 4 FMAs instead of half of one, so
shared memory stops being the bottleneck. Drag the tile size and watch the traffic:

```widget
tiling n=12 tile=32 bytes=4
```

### The register-tiled inner loop

```cuda
// block tile 128 x 128 x 8; 256 threads; each thread owns an 8 x 8 piece of C in registers
float acc[8][8] = {};
float a[8], b[8];
for (int k0 = 0; k0 < K; k0 += BK) {
    load_tiles(As, Bs, k0);                    // coalesced, float4, A stored transposed: As[k][m]
    __syncthreads();
    for (int k = 0; k < BK; k++) {
        for (int i = 0; i < 8; i++) a[i] = As[k][ty * 8 + i];
        for (int j = 0; j < 8; j++) b[j] = Bs[k][tx * 8 + j];
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                acc[i][j] += a[i] * b[j];      // 64 FMAs from 16 shared-memory loads
    }
    __syncthreads();
}
// epilogue: store the 64 accumulators
```

Details that matter in practice:

- **A is stored transposed** in shared memory, so that the 8 values a thread needs are contiguous and can be read as
  two `float4`s.
- The loops over `i` and `j` have constant bounds, so the compiler unrolls them into 64 FMA instructions with the
  accumulators in registers. This thread needs about 64 + 16 + a few registers; an SM holds its maximum of 64 warps
  only up to 32 registers per thread, so this kernel runs at reduced occupancy. That is fine: a GEMM is compute-bound, it needs few warps
  with long, uninterrupted runs of FMAs, not many warps waiting on memory.
- **Warp tiling** arranges thread tiles so that one warp covers a compact piece of C (say 64 × 32) and reads
  shared memory in conflict-free patterns.

### Tensor Cores from one warp: `mma.sync`

On Ampere-class GPUs one warp issues `mma.sync.aligned.m16n8k16`: a 16 × 8 piece of C gets 16 products added per
element, 2,048 FMAs in one instruction. The operands and the accumulator are **fragments**: each lane holds a
few elements in its registers, at positions fixed by the instruction. With `group = lane / 4` (0 to 7) and
`t = lane % 4`:

| Fragment (FP16 inputs) | Elements per lane | Row | Column |
|---|---|---|---|
| A, 16 × 16 (`M × K`) | 8: `a0 … a7` | `group`, plus 8 for `a2, a3, a6, a7` | `2t + (i & 1)`, plus 8 for `a4 … a7` |
| B, 16 × 8 (`K × N`) | 4: `b0 … b3` | `2t + (i & 1)`, plus 8 for `b2, b3` | `group` |
| C and D, 16 × 8 (`M × N`), FP32 | 4: `c0 … c3` | `group`, plus 8 for `c2, c3` | `2t + (i & 1)` |

So lane 0 holds `C[0][0], C[0][1], C[8][0], C[8][1]`, and lane 5 (group 1, `t = 1`) holds `C[1][2], C[1][3], C[9][2],
C[9][3]`. You need this map in two places: when you fill fragments from shared memory, and in the epilogue, when
each lane writes the elements of C that it owns. (Other shapes and data types have their own maps; the PTX manual
lists them all.)

`ldmatrix` loads fragments in this layout straight from shared memory: each lane supplies the address of one
16-byte row of an 8 × 8 block of 16-bit values, and the instruction distributes the values across the warp. This is why
swizzles work on 16-byte chunks.

A warp does not stop at one 16 × 8 piece. It keeps several accumulator fragments in registers (for example a 64 × 64
warp tile is 4 × 8 = 32 `mma` outputs) and reuses each loaded A fragment against several B fragments: register tiling
again, with fragments instead of scalars.

### The portable API: WMMA

`nvcuda::wmma` hides the fragment layout behind opaque types. It is the easy way to use Tensor Cores from CUDA C++,
at some cost in speed (it loads fragments from memory with its own layout, and the shapes are fixed at 16 × 16 × 16
for FP16):

```cuda
#include <mma.h>
using namespace nvcuda;

wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;

wmma::fill_fragment(c, 0.0f);
for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + row * lda + k, lda);     // all 32 lanes call these together
    wmma::load_matrix_sync(b, B + col * ldb + k, ldb);     // B is stored column-major here
    wmma::mma_sync(c, a, b, c);                            // c += a * b
}
wmma::store_matrix_sync(C + row * ldc + col, c, ldc, wmma::mem_row_major);
```

The accumulator is FP32 even when the inputs are FP16 or FP8: products are exact enough, and the sum over K is where
precision would be lost.

### The main loop is a pipeline

Tensor Cores consume data so quickly that the kernel becomes a logistics problem. A production kernel keeps a ring of
shared-memory **stages** filled by asynchronous copies (`cp.async` on Ampere, TMA on Hopper) while the warps issue
MMAs on the oldest stage, as in the memory-access track. Per K step: wait for a stage, `ldmatrix`, `mma`, release the
stage, start the copy that refills it. The number of stages is bounded by shared memory: a stage of a
`128 × 128 × 32` FP16 block tile is `(128·32 + 32·128) × 2 B = 16 KB`.

### The epilogue

After the last K step the accumulators hold C in FP32. The **epilogue** converts and stores them, and it is the
cheapest place in the whole network to do more: add a bias, apply the activation, scale, quantize to FP8 for the next
layer, or accumulate into an existing C. Each of these, done as a separate kernel, would read and write the whole
matrix again. CUTLASS calls this *epilogue fusion*.

### When the shape does not fit

- **Ragged sizes.** Dimensions that are not multiples of the tile are padded by the kernel (or handled by TMA, which
  zero-fills out-of-bounds elements). One token in a decode step uses 1/64 of a 64-row Tensor Core tile.
- **Few output tiles, long K.** A `256 × 256` output with `K = 262,144` has only four 128 × 128 output tiles: four blocks
  do all the work while the other SMs idle. **Split-K** cuts the K range into `s` pieces; `s` blocks per output tile
  each compute a partial C, and a final step sums the partials. It costs extra workspace (or atomics) and a reduction.
- **Stream-K** generalizes this: line up all MMA iterations of all output tiles in one sequence and give every SM an
  equal, contiguous share. A tile that is split between two blocks gets a small fix-up to combine its two partial
  sums. Every SM is busy for any shape, without tuning a split factor.
- **Many small GEMMs** (batched attention heads, MoE experts): batch them into one launch so that blocks, not launches,
  iterate over the problems.

### Where to go next
- **In the lab:** the CUDA kernels lab has a track beside this one, "Deep dive: GEMM, from tiles to Tensor Cores": [MoE grouped matmul](#/gym/gpu/moe_matmul).
- CUDA kernels lab: [matmul](#/gym/gpu/matmul) (register tiles), [FP16 GEMM](#/gym/gpu/gemm_fp16) (`wmma`, then `mma.sync`),
  [MoE matmul](#/gym/gpu/moe_matmul) (many small problems).
- The next track takes the same kernel to Hopper and Blackwell.
- *Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU* (Osama, Merrill,
  and others).
