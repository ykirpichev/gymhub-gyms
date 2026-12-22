#### The idea
Neighbouring outputs share `K - 1` of their inputs. Let one thread write four neighbouring outputs and walk over their inputs
once. It keeps the last three inputs in registers, so every step loads one new input and one weight, and uses the input for all
four outputs.

#### A solution
```cuda
// Each thread writes 4 outputs. It walks once over the inputs that they need.
__global__ void conv1d_kernel(const float* A, const float* W, float* C, int N, int K) {
    int out = N - K + 1;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= out) return;
    if (i + 4 > out) {                               // the last few outputs, one by one
        for (; i < out; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i + k] * W[k];
            C[i] = acc;
        }
        return;
    }
    float a = A[i], b = A[i + 1], c = A[i + 2];
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int k = 0; k < K; ++k) {
        float d = A[i + k + 3], w = W[k];            // one new input per step
        c0 += a * w; c1 += b * w; c2 += c * w; c3 += d * w;
        a = b; b = c; c = d;
    }
    *reinterpret_cast<float4*>(C + i) = make_float4(c0, c1, c2, c3);   // one 16-byte store
}

extern "C" void solve(const float* A, const float* W, float* C, int N, int K) {
    int out = N - K + 1;
    conv1d_kernel<<<(out + 1023) / 1024, 256>>>(A, W, C, N, K);
    cudaDeviceSynchronize();
}
```

#### What it costs
`2K` FLOPs per output against 8 bytes of traffic (one read, one write). With the benchmark's `K = 7` that is under 2 FLOPs per
byte, so the arithmetic is not the limit. The number of loads is. Times on a Jetson Orin:

| Version | Loads per output, `K = 7` | Time |
| --- | --- | --- |
| One output per thread, straight from global memory | 14 | 7.5 ms |
| The block's inputs and weights in shared memory | 14, from shared memory | 9.3 ms |
| Four outputs per thread, inputs in registers | 4.25 | 4.4 ms |

The shared tile is the textbook answer, and here it loses to the simplest kernel. The L1 cache already serves the repeated reads,
so the tile only adds a copy and a barrier. Registers win because they remove loads instead of moving them.

#### Pitfalls
- The end: four outputs need `K + 3` inputs. When fewer than four outputs are left, the walk would read past the end of `A`.
- With a shared tile, the last threads of a block need `K - 1` inputs past the block's own range (the halo). And keep
  `__syncthreads()` outside `if (i < N - K + 1)`, or some threads of the last block skip it.
- Flipping `W`. This is cross-correlation, as in deep learning libraries.

#### Follow-up answers

- **How big is the halo for a kernel of width K, and who loads it?** `K - 1` extra inputs per block. Each block loads its own halo, so neighbouring blocks read those few values twice. With 256 outputs per block and `K = 7` that is about 2% extra traffic.
- **Put the filter in constant memory. Why does that help when every thread reads the same weight?** Constant memory has its own cache in every SM, and a read of the same address by the whole warp is served once and broadcast. The weights then cost no global or L1 bandwidth. The limit is 64 KB and read-only access from the kernel.
- **How does the arithmetic intensity change as K grows?** It grows linearly: `2K` FLOPs per 8 bytes, so `K / 4` FLOP per byte. At `K = 7` the kernel is memory-bound. On a GPU with 20 FLOP per byte in FP32, it becomes compute-bound near `K = 80`.
