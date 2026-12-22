#### The idea
Elementwise with a twist in the layout: the gate and the up value for `(r, c)` sit `cols` apart in the same row.
One thread per output element reads both and writes one.

#### A solution
```cuda
__global__ void swiglu_kernel(const float* X, float* Y, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * cols) return;
    size_t r = idx / cols, c = idx % cols;
    const float* x = X + r * 2 * cols;
    float g = x[c], u = x[cols + c];
    Y[idx] = g / (1.0f + expf(-g)) * u;
}

extern "C" void solve(const float* X, float* Y, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    swiglu_kernel<<<(n + 255) / 256, 256>>>(X, Y, rows, cols);
    cudaDeviceSynchronize();
}
```

#### What it costs
12 bytes per output (two reads, one write) and a handful of FLOPs: memory-bound. Both reads coalesce, since
consecutive threads read consecutive `c` in each half. In a real model this activation is fused into the epilogue of
the matmul that produced `X`, so the `rows × 2·cols` intermediate never goes to memory.

#### Pitfalls
- Reading the up value from the next row (`X[(r + 1) * cols + c]`) instead of the second half of the same row.
- `silu(g) = g * sigmoid(g)`; using `sigmoid(g)` alone gives the GLU variant, not SwiGLU.

#### Follow-up answers

- **Count the bytes per element fused versus unfused.** Fused: 12 bytes per output (read the gate, read the up value, write one). Unfused: SiLU reads and writes the gate (8), then the multiply reads two tensors and writes one (12), so 20 in total.
- **Why do LLM MLPs use gated units with a hidden size of about 8/3 of the model width?** A gated MLP has three weight matrices where the classic one has two. With hidden size `h`, the counts are `3dh` against `2d · 4d`, and `h = 8d/3` makes them equal, so the comparison is fair at the same parameter count.
- **Could you fuse this into the matmul that produces the two inputs? What would the epilogue look like?** Yes, if one block computes the matching tiles of both halves. The epilogue then holds gate and up values of the same `(r, c)` in registers and writes `silu(g) * u`, so the `rows × 2·cols` intermediate never reaches memory. The scheduling is the hard part, because the two tiles sit `cols` columns apart.
