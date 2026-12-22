#### The idea
The same one-thread-per-element pattern as `vector_add`, with `fmaxf` as the operation.

#### A solution
```cuda
__global__ void relu_kernel(const float* A, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = fmaxf(A[i], 0.0f);
}

extern "C" void solve(const float* A, float* C, int N) {
    relu_kernel<<<(N + 255) / 256, 256>>>(A, C, N);
    cudaDeviceSynchronize();
}
```
The grid is rounded up, so the last block may have idle threads; `if (i < N)` stops them.

#### What it costs
8 bytes per element (read 4, write 4) and almost no math, so the kernel runs at memory speed. Branching
(`A[i] > 0 ? A[i] : 0`) gives the same speed here: the compiler turns it into a select, and even divergent lanes would
be hidden behind memory latency.

#### Pitfalls
- `max(A[i], 0)` with an integer `0` does not compile: nvcc finds several overloads that fit equally well. Write `0.0f`.
- `fmaxf(NaN, 0.0f)` returns 0, while `torch.relu` passes NaN through. The tests have no NaN, but a real activation that
  hides one makes a diverging training run harder to debug.

#### Follow-up answers

- **Fuse ReLU into the matmul or bias add before it. What does that save, in bytes per element?** 8 bytes per element: the separate kernel's read of the tensor and its write. The fused `max` adds one instruction to a kernel that already holds the value in a register.
- **Write the backward. What does it need from the forward pass?** `dA[i] = A[i] > 0 ? dC[i] : 0`. It needs only the sign of the input, and the output has the same information (`C[i] > 0`), so you can keep the output and drop the input. A one-bit mask is enough.
- **Does a branch (`x > 0 ? x : 0`) cause warp divergence here? (Hint: look at the generated instruction.)** No. The compiler turns such a small choice into a select or a max instruction, so there is no jump and every lane runs the same code. Divergence needs a real branch with different work on each side.
