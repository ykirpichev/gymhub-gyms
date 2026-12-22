#### The idea
The 2D version of `conv1d`. One thread writes four outputs next to each other. For every filter row it slides over the inputs
once, with the last three in registers, so each input it loads serves all four outputs. The filter is in constant memory, where
one read serves a whole warp.

#### A solution
```cuda
__constant__ float filt[15 * 15];                   // one read serves the whole warp

__global__ void conv2d_kernel(const float* A, float* C, int H, int W, int KH, int KW) {
    int OH = H - KH + 1, OW = W - KW + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= OH || j >= OW) return;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int u = 0; u < KH; ++u) {
        const float* row = A + (size_t)(i + u) * W;
        float a = row[j], b = row[min(j + 1, W - 1)], c = row[min(j + 2, W - 1)];
        for (int v = 0; v < KW; ++v) {
            float d = row[min(j + v + 3, W - 1)], f = filt[u * KW + v];
            c0 += a * f; c1 += b * f; c2 += c * f; c3 += d * f;
            a = b; b = c; c = d;
        }
    }
    float* out = C + (size_t)i * OW + j;
    out[0] = c0;
    if (j + 1 < OW) out[1] = c1;
    if (j + 2 < OW) out[2] = c2;
    if (j + 3 < OW) out[3] = c3;
}

extern "C" void solve(const float* A, const float* F, float* C, int H, int W, int KH, int KW) {
    cudaMemcpyToSymbol(filt, F, KH * KW * sizeof(float), 0, cudaMemcpyDeviceToDevice);
    dim3 threads(32, 8);
    dim3 blocks((W - KW + 1 + 127) / 128, (H - KH + 1 + 7) / 8);
    conv2d_kernel<<<blocks, threads>>>(A, C, H, W, KH, KW);
    cudaDeviceSynchronize();
}
```

#### What it costs
`2 · KH · KW` FLOPs per output. The benchmark has a 7 × 7 filter and 16.7 million outputs. Times on a Jetson Orin:

| Version | Time |
| --- | --- |
| One output per thread, straight from global memory | 35.2 ms |
| A 16 × 16 block with its input tile and the filter in shared memory | 35.8 ms |
| Four outputs per thread, filter in global memory | 20.1 ms |
| The same with the filter in constant memory | 17.5 ms |

The shared tile gains nothing here. The first version does 98 loads per output, and the tile does the same 98 from shared memory.
The sliding window does `7 · (7 + 3) / 4`, about 18 loads of `A`, and a quarter of the filter reads.

#### Pitfalls
- Output index arithmetic: `C` has `OW = W - KW + 1` columns, not `W`.
- The window looks up to three columns past the last output's inputs. Clamp the column, or the last rows read past the end of `A`.
- With a shared tile, one element per thread only covers 16 × 16. The halo needs a loop: `for (t = tid; t < th * tw; t += 256)`.
- Real CNN layers have channels and batches, and libraries turn them into a GEMM (im2col) or use Winograd/FFT.
  Mention it if asked how cuDNN does it.

#### Follow-up answers

- **Sketch the shared-memory tile with its halo for a 3×3 filter and a 16×16 block.** 18 × 18 values: 16 × 16 plus a halo of `K - 1 = 2` in each direction. The output at `(r, c)` reads tile rows `r` to `r + 2` and columns `c` to `c + 2`. Neighbouring blocks load the shared border twice.
- **What is im2col, and what does it cost in memory? When do libraries use implicit GEMM instead?** im2col copies every input window into a column of a matrix, so the convolution becomes one GEMM. It can take up to `KH · KW` times the input's memory. Implicit GEMM never builds that matrix: it computes the input address while loading each tile, and libraries prefer it on GPUs.
- **Why do GPU convolution libraries prefer channels-last (NHWC) layouts?** The GEMM sums over channels. In NHWC all channels of a pixel are contiguous, so a tile loads with wide, coalesced reads. In NCHW they are `H · W` elements apart.
