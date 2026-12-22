#### The idea
Elementwise again, now with real math per element. Write the formula once with the constants as `float` literals.

#### A solution
```cuda
__global__ void gelu_kernel(const float* X, float* Y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = X[i];
        float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        Y[i] = 0.5f * x * (1.0f + tanhf(u));
    }
}

extern "C" void solve(const float* X, float* Y, int N) {
    gelu_kernel<<<(N + 255) / 256, 256>>>(X, Y, N);
    cudaDeviceSynchronize();
}
```

#### What it costs
About 15 FLOPs including `tanhf` per 8 bytes: still memory-bound on any modern GPU, whose ridge point is above
10 FLOPs per byte for FP32. This is why frameworks fuse activations into the matmul before them: on its own, GELU
costs a full read and write of the tensor.

Times on a Jetson Orin:

| Version | Time | Against PyTorch |
| --- | --- | --- |
| `double` constants and `tanh` | 89.8 ms | 0.09x |
| `float` only, the solution above | 5.3 ms | 1.56x |
| `float4` loads and stores | 4.3 ms | 1.95x |

#### Pitfalls
- `0.044715` without the `f` suffix is a `double`, and the whole expression is computed in FP64, which is many times
  slower on consumer GPUs.
- Using the exact erf form (`x * normcdff(x)`) when the task asks for the tanh approximation. The two differ by up to about
  5e-4, most of all near `|x| = 2.7`, and the tolerance here is 1e-5.

#### Follow-up answers

- **The exact GELU uses `erf`, the approximation `tanh`. Which would you ship, and how do you check the error?** Ship the one the model was trained with; mixing them changes every activation by up to about 5e-4. To check an implementation, compare it with a float64 version on a dense grid from about -10 to 10 and report the largest absolute and relative error.
- **What does `--use_fast_math` change, and when is it unsafe?** It allows approximate division and square root, flushes denormals to zero and replaces functions such as `expf` with faster, less accurate versions. It is unsafe when you depend on correctly rounded results, on tiny values, or on exact handling of special cases, for instance when you compare bit for bit with a reference.
- **Fuse GELU with the bias add of the matmul before it. What is the speedup if both were memory-bound?** About 2×. Separately, the bias add reads and writes the tensor (8 bytes per element) and so does GELU (8 more). Fused, the tensor is read and written once. Fusing both into the matmul removes the read as well.
