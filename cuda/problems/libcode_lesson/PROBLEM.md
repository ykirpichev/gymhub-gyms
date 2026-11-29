# Lesson: calling the libraries like someone who wrote them

The library track told you *what each library is for*. This lesson is about using them the way their authors do: who
owns the memory, when a call synchronizes, where the hidden passes over your data are, and what the code that
replaces your hand-written kernel looks like. The GPU gym's Advanced track has you write six of these kernels
yourself; here is what you are competing with.

### CUB: algorithms that never allocate

CUB's device-wide algorithms (`cub::DeviceReduce`, `DeviceScan`, `DeviceSelect`, `DevicePartition`,
`DeviceRadixSort`, `DeviceMergeSort`, `DeviceHistogram`, `DeviceRunLengthEncode`) share one convention: **you** own the
scratch memory, and every algorithm is called twice.

```cuda
#include <cub/cub.cuh>

struct Positive { __host__ __device__ bool operator()(float x) const { return x > 0.0f; } };

void compact(const float* d_in, float* d_out, int* d_count, int n) {
    void*  d_temp = nullptr;
    size_t temp_bytes = 0;
    // 1. Size query: with a null pointer nothing runs, temp_bytes is filled in.
    cub::DeviceSelect::If(d_temp, temp_bytes, d_in, d_out, d_count, n, Positive());
    cudaMalloc(&d_temp, temp_bytes);
    // 2. The real call, with the same arguments.
    cub::DeviceSelect::If(d_temp, temp_bytes, d_in, d_out, d_count, n, Positive());
    cudaFree(d_temp);
}
```

Why the ceremony? An allocation can cost more than the algorithm for small inputs, and a library that allocates
behind your back cannot be used in a hot loop. With the two-phase call you query once, allocate once (or take the
bytes from your own pool) and reuse the buffer for every later call of the same size.

Three more facts that matter in practice:

- The count of selected elements is written to **device** memory (`d_count`). Reading it on the host is a copy and a
  synchronization, so chain GPU work on it when you can.
- `cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, d_keys_in, d_keys_out, d_values_in, d_values_out, n)` needs a
  second buffer for keys and for values. The `cub::DoubleBuffer` overload lets the sort ping-pong between two buffers
  you provide and tells you which one holds the result.
- Radix sort can be told which bits matter: `SortPairs(…, n, begin_bit, end_bit)`. Sorting 20-bit keys takes fewer
  passes than sorting 32-bit ones.

CUB also has **building blocks for your own kernels**, which is how the device-wide algorithms are built:

```cuda
__global__ void block_sums(const float* in, float* out) {
    using BlockReduce = cub::BlockReduce<float, 256>;        // 256 threads per block
    __shared__ typename BlockReduce::TempStorage temp;
    float v = in[blockIdx.x * 256 + threadIdx.x];
    float sum = BlockReduce(temp).Sum(v);                    // valid in thread 0 only
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}
```

`cub::BlockScan`, `BlockRadixSort`, `BlockHistogram`, `BlockLoad` and `BlockStore`, and `cub::WarpReduce` and
`WarpScan` follow the same pattern: a type parameterized by the block size, a `TempStorage` you place in shared
memory, and a collective call made by every thread. They are tuned per architecture, so a `BlockReduce` is usually
faster than the reduction you would write.

### Thrust: the STL, with hidden costs you can avoid

Thrust wraps the same algorithms in an STL-like interface and owns memory for you:

```cuda
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>

thrust::device_vector<int>   keys(h_keys.begin(), h_keys.end());     // allocate + copy to the GPU
thrust::device_vector<float> vals(h_vals.begin(), h_vals.end());
thrust::sort_by_key(keys.begin(), keys.end(), vals.begin());          // radix sort for primitive keys
auto ends = thrust::reduce_by_key(keys.begin(), keys.end(), vals.begin(), out_keys.begin(), out_sums.begin());
```

That is a GPU group-by in two lines. The costs to know about:

- **Element access from the host.** `vals[i]` on a `device_vector` is a separate device-to-host transfer every time.
  A host loop over a device vector is the slowest program you can write with Thrust.
- **Every algorithm allocates** its temporary storage, and by default **synchronizes** before returning. In a loop,
  give it a pooling allocator through the execution policy (`thrust::cuda::par(alloc)`), and use
  `thrust::cuda::par_nosync` when nothing on the host needs the result yet.
- **Each call is a pass over memory.** `thrust::transform` followed by `thrust::reduce` reads the data, writes a
  temporary and reads it again. `thrust::transform_reduce`, or a `thrust::transform_iterator` fed to `reduce`, fuses
  them into one pass with no temporary. *Fancy iterators* (`counting_iterator`, `constant_iterator`,
  `transform_iterator`, `zip_iterator`, `permutation_iterator`) are how you fuse in Thrust.
- `reduce_by_key` and `unique` work on **consecutive** equal keys, like their STL cousins. Sort first.

Thrust and your own kernels mix freely: `thrust::raw_pointer_cast(v.data())` gives the device pointer to pass to a
kernel, and a raw device pointer can be given to any algorithm with the `thrust::device` policy:
`thrust::sort(thrust::device, ptr, ptr + n)`.

### cuBLAS: plans, not calls

`cublasSgemm` is the first function everyone calls. The parts of the library that decide performance come after it.

- **The handle and the stream.** `cublasCreate` builds a context that is expensive: create it once per thread.
  `cublasSetStream` makes later calls enqueue on your stream; most calls are asynchronous.
- **Column-major.** cuBLAS follows Fortran. For row-major data, compute `Cᵀ = Bᵀ Aᵀ`: swap the operands and the
  dimensions (the library track has an exercise on this).
- **Mixed precision.** `cublasGemmEx` takes the element types of the operands and a compute type, which is how you run
  FP16 operands on Tensor Cores with FP32 accumulation.
- **Many small matrices.** One 8 × 8 GEMM cannot fill a GPU. `cublasSgemmBatched` takes arrays of pointers;
  `cublasSgemmStridedBatched` takes one buffer in which matrix `i` starts at `A + i * strideA`, which is what a
  `(batch, m, k)` tensor is. The strided form is the one frameworks use.
- **cuBLASLt** is the GEMM interface built for deep learning. You describe the operation once, ask for an algorithm,
  and reuse the plan:

```cuda
cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);              // accumulate in FP32
cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16F, m, k, lda);                 // FP16 operands, any layout
…
cublasLtMatmulAlgoGetHeuristic(lt, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &result, &found);
cublasLtMatmul(lt, op, &alpha, A, a_desc, B, b_desc, &beta, C, c_desc, C, c_desc,
               &result.algo, workspace, workspace_bytes, stream);
```

  With `epilogue = CUBLASLT_EPILOGUE_RELU_BIAS` this single call is the GPU gym's `linear_fp16`: a Tensor Core GEMM
  with the bias and the activation fused in. The heuristic search is the expensive part, so do it once per shape and
  keep the result. Layouts can be declared row-major (`CUBLASLT_MATRIX_LAYOUT_ORDER`), so no transposition tricks.

`torch.nn.functional.linear` on FP16 tensors ends up in these calls. When your kernel loses to PyTorch, this is what
it lost to.

### CUTLASS: a GEMM you can take apart

cuBLAS is closed. CUTLASS is NVIDIA's open, header-only collection of the same ideas, and reading it is the best
course on GEMM there is. Its kernels separate what this course has taught as steps:

| Piece | What it is | Where you met it |
|---|---|---|
| **Tile shapes** | the threadblock tile, the warp tile and the instruction shape, for example 128 × 128 × 32, 64 × 64 × 32 and 16 × 8 × 16 | shared-memory and register tiles |
| **Mainloop** | a multi-stage pipeline: asynchronous copies fill stage `s + 1` while the warps multiply stage `s` | the asynchronous copies of the memory deep dive |
| **MMA atom** | one Tensor Core instruction and its register layout | `mma.sync` in the toolchain lesson |
| **Epilogue** | what happens to the accumulators on the way out: scale, bias, activation, conversion, store | `linear_fp16` |
| **Scheduler** | which block computes which tile: data-parallel, split-K, stream-K | the GEMM deep dive |

CUTLASS 3 expresses all of them with **CuTe**. A `Layout` is a shape and a stride; a `Tensor` is a pointer plus a
layout; and the algorithms are generic over them:

```cuda
// One block's view, in the style of the CuTe tutorials (abridged).
Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, 1));     // row-major M x K
Tensor gA = local_tile(mA, tile_shape, block_coord, Step<_1, X, _1>{});            // this block's tiles: (BLK_M, BLK_K, k)
Tensor sA = make_tensor(make_smem_ptr(smem_a), sA_layout);                         // (BLK_M, BLK_K) in shared memory

ThrCopy thr_copy = copy_a.get_slice(threadIdx.x);
Tensor tAgA = thr_copy.partition_S(gA);            // this thread's part of the source
Tensor tAsA = thr_copy.partition_D(sA);            // ... and of the destination
ThrMMA thr_mma = mma.get_slice(threadIdx.x);
Tensor tCrA = thr_mma.partition_fragment_A(sA);    // this thread's operand registers

for (int k = 0; k < k_tiles; ++k) {
    copy(copy_a, tAgA(_, _, k), tAsA);             // global -> shared (cp.async or TMA, chosen by the copy atom)
    …
    gemm(mma, tCrA, tCrB, tCrC);                   // registers: the Tensor Core instruction, tiled over the warp
}
```

Nowhere does this code say which lane holds which element or how a tile is swizzled: those facts live in the layouts
and the atoms. Changing the instruction (`mma.sync` to `wgmma`), the copy (`cp.async` to TMA) or the shared-memory
swizzle is a change of a type, not of the loop. That is the whole point of CuTe, and it is also why CUTLASS error
messages are long.

### The same kernel in Triton

```python
@triton.jit
def matmul(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k)[None, :], mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(b_ptr + (k + offs_k)[:, None] * N + offs_n[None, :], mask=offs_n[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
```

Triton's unit is the **block program**: you write what one tile does with whole-tile loads, a `dot` and a store, and
the compiler decides the rest: threads per block, shared-memory staging and its swizzle, the Tensor Core instruction,
the register layout. Bounds are handled with masks instead of separate edge code. Tile sizes, `num_warps` and
`num_stages` are tuning parameters you sweep.

| | cuBLAS / cuDNN | CUB / Thrust | Triton | CUTLASS / CuTe | Raw CUDA |
|---|---|---|---|---|---|
| You write | a call | a call, or a block primitive in your kernel | one tile's math | layouts, atoms and the main loop | everything |
| Fusing your own epilogue or mask | only what the API offers | functors and fancy iterators | natural | natural, more code | natural |
| Control of the memory pipeline | none | none | a few knobs | complete | complete |
| New hardware features (TMA, clusters, `wgmma`) | inside | inside | when the compiler supports them | first-class | by inline PTX |
| Typical use | standard GEMM, convolutions | sort, scan, select, reduce | fused ops in a framework, research | production GEMM, convolution and attention kernels | when nothing else fits |

A practical rule: **call the library when the operation is standard, write Triton when it is a fusion of standard
pieces, drop to CUTLASS or CUDA when the last 20% matters and you can afford to maintain it.** And benchmark against
the library either way: it is the baseline your kernel has to justify itself against.

### Where to go next
- The GPU gym's Advanced track: write [compaction](#/gym/gpu/compact), [key-value radix sort](#/gym/gpu/sort_pairs),
  [merge path](#/gym/gpu/merge_sorted) and the [fused FP16 linear layer](#/gym/gpu/linear_fp16), then time the
  library call that does the same job.
- The CuTe tutorials in the CUTLASS repository (`examples/cute/tutorial`) build a GEMM in three files of increasing
  sophistication.
