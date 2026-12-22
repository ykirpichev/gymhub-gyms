#### The idea
The naive kernel (one thread per output, a loop over `k`) reads each input element `N` or `M` times from global
memory. Tiling turns that into on-chip reuse: a block loads a `T × T` tile of `A` and of `B` into shared memory, every
thread reads them `T` times, and the block walks along `K` one tile pair at a time (the diagram in the statement).

#### A solution
```cuda
#define T 32

__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[T][T], Bs[T][T];
    int row = blockIdx.y * T + threadIdx.y, col = blockIdx.x * T + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[threadIdx.y][threadIdx.x] = (row < M && k0 + threadIdx.x < K) ? A[(size_t)row * K + k0 + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (k0 + threadIdx.y < K && col < N) ? B[(size_t)(k0 + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(T, T), blocks((N + T - 1) / T, (M + T - 1) / T);
    matmul_tiled<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

#### What it costs
`2MNK` FLOPs over at least `4(MK + KN + MN)` bytes: for 4096 × 4096 FP32 that is an intensity above 600, far right of
the ridge point. A matmul *should* be compute-bound, and the ladder is about getting there:

| Step | What it fixes |
|---|---|
| naive, one output per thread | (baseline) every product re-reads global memory |
| shared-memory tiles (above) | global traffic drops by `T`; now limited by shared-memory loads, two per FMA |
| register tiles: each thread computes 4 × 4 or 8 × 8 outputs | one shared load feeds many FMAs |
| vectorized `float4` loads, transposed `A` tile | load instructions and bank conflicts |
| double buffering (load tile `k+1` while computing `k`) | waiting on memory between tiles |
| Tensor Cores (TF32/BF16, see `gemm_fp16`) | the FP32 FMA ceiling itself |

Time each step against `torch.matmul`, which is cuBLAS in FP32. The tiled kernel above is still a few times slower; closing
most of the rest takes the register tiles and wide loads in the table.

#### Pitfalls
- Missing bounds on the tile loads: sizes that are not multiples of `T` read garbage, and the zero padding matters
  because padded products are summed.
- One `__syncthreads()` instead of two: the next iteration overwrites the tile while slow threads still read it.
- TF32 Tensor Cores (`torch.backends.cuda.matmul.allow_tf32`) are about 1e-3 off and fail the FP32 tolerance.

#### Follow-up answers

- **What are the arithmetic intensity and the roofline time of your size? Is it compute-bound?** At 2048³ it is 17.2 GFLOP over 50 MB, about 340 FLOP per byte. On a GPU with 60 TFLOP/s in FP32 and 3 TB/s, the arithmetic takes 0.29 ms and the compulsory traffic 0.02 ms, so it is firmly compute-bound.
- **Walk through: coalescing, shared-memory tiles, register tiles, vectorized loads, double buffering, Tensor Cores.** Coalescing gives full-width loads. Shared tiles cut global traffic by the tile size. Register tiles make one shared load feed many multiply-adds. Vector loads cut the instruction count. Double buffering hides the memory latency. Tensor Cores raise the ceiling itself.
- **How do you pick BM, BN and BK? What limits them?** Global traffic per FLOP falls as `1/BM + 1/BN`, so make both large. The limits are registers, since each thread holds `BM · BN / threads` accumulators, and shared memory, since `(BM + BN) · BK` elements per buffer must fit. `BK` sets how much work is done per barrier.
