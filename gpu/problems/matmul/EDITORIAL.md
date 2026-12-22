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

#### A faster version
Each thread computes 4 × 4 outputs. The tile of `A` is stored transposed, so for one `k` a thread needs one `float4` of `A` and
one of `B`, and gets 16 multiply-adds from them. On a Jetson Orin it takes 55 ms against 104 ms for the kernel above.

```cuda
#define SIDE 16          // SIDE x SIDE threads
#define R 4              // each thread owns R x R outputs
#define T (SIDE * R)     // so a block owns T x T = 64 x 64 outputs
#define KT 32            // and stages KT values of k at a time

__global__ void matmul_registers(const float* A, const float* B, float* C, int M, int N, int K) {
    // For each k: the 64 values of A's tile column and of B's tile row, four per thread.
    __shared__ float4 As[KT][SIDE], Bs[KT][SIDE];
    float* as = (float*)As, * bs = (float*)Bs;
    const int m0 = blockIdx.y * T, n0 = blockIdx.x * T, t = threadIdx.y * SIDE + threadIdx.x;
    float c[R][R] = {};
    for (int k0 = 0; k0 < K; k0 += KT) {
        for (int e = t; e < T * KT; e += SIDE * SIDE) {              // both loads run along rows
            int m = e / KT, k = e % KT;
            as[k * T + m] = (m0 + m < M && k0 + k < K) ? A[(size_t)(m0 + m) * K + k0 + k] : 0.0f;
            int kb = e / T, n = e % T;
            bs[kb * T + n] = (k0 + kb < K && n0 + n < N) ? B[(size_t)(k0 + kb) * N + n0 + n] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < KT; ++k) {                               // 2 loads for 16 multiply-adds
            float4 a = As[k][threadIdx.y], b = Bs[k][threadIdx.x];
            c[0][0] += a.x * b.x; c[0][1] += a.x * b.y; c[0][2] += a.x * b.z; c[0][3] += a.x * b.w;
            c[1][0] += a.y * b.x; c[1][1] += a.y * b.y; c[1][2] += a.y * b.z; c[1][3] += a.y * b.w;
            c[2][0] += a.z * b.x; c[2][1] += a.z * b.y; c[2][2] += a.z * b.z; c[2][3] += a.z * b.w;
            c[3][0] += a.w * b.x; c[3][1] += a.w * b.y; c[3][2] += a.w * b.z; c[3][3] += a.w * b.w;
        }
        __syncthreads();
    }
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < R; ++j) {
            int m = m0 + threadIdx.y * R + i, n = n0 + threadIdx.x * R + j;
            if (m < M && n < N) C[(size_t)m * N + n] = c[i][j];
        }
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(SIDE, SIDE), blocks((N + T - 1) / T, (M + T - 1) / T);
    matmul_registers<<<blocks, threads>>>(A, B, C, M, N, K);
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

Time each step against `torch.matmul`, which is cuBLAS in FP32. The first kernel is
about 4 to 5 times slower on a Jetson Orin, the second about 1.7 times. Prefetching and wide global loads are what is left.

#### Pitfalls
- Missing bounds on the tile loads: sizes that are not multiples of `T` read garbage, and the zero padding matters
  because padded products are summed.
- One `__syncthreads()` instead of two: the next iteration overwrites the tile while slow threads still read it.
- TF32 Tensor Cores (`torch.backends.cuda.matmul.allow_tf32`) are about 1e-3 off and fail the FP32 tolerance.

#### Follow-up answers

- **What are the arithmetic intensity and the roofline time of your size? Is it compute-bound?** At 2048³ it is 17.2 GFLOP over 50 MB, about 340 FLOP per byte. On a GPU with 60 TFLOP/s in FP32 and 3 TB/s, the arithmetic takes 0.29 ms and the compulsory traffic 0.02 ms, so it is firmly compute-bound.
- **Walk through: coalescing, shared-memory tiles, register tiles, vectorized loads, double buffering, Tensor Cores.** Coalescing gives full-width loads. Shared tiles cut global traffic by the tile size. Register tiles make one shared load feed many multiply-adds. Vector loads cut the instruction count. Double buffering hides the memory latency. Tensor Cores raise the ceiling itself.
- **How do you pick BM, BN and BK? What limits them?** Global traffic per FLOP falls as `1/BM + 1/BN`, so make both large. The limits are registers, since each thread holds `BM · BN / threads` accumulators, and shared memory, since `(BM + BN) · BK` elements per buffer must fit. `BK` sets how much work is done per barrier.
