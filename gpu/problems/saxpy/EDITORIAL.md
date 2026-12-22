#### The idea
One thread per element again; `alpha` arrives by value, so every thread already has it in a register.

#### A solution
```cuda
__global__ void saxpy_kernel(const float* A, const float* B, float* C, float alpha, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = fmaf(alpha, A[i], B[i]);    // one fused multiply-add
}

extern "C" void solve(const float* A, const float* B, float* C, float alpha, int N) {
    saxpy_kernel<<<(N + 255) / 256, 256>>>(A, B, C, alpha, N);
    cudaDeviceSynchronize();
}
```

#### What it costs
12 bytes and 2 FLOPs per element: memory-bound, the same time as `vector_add`. That is the point of the exercise:
the extra multiply is free.

#### Pitfalls
- Treating `alpha` as a pointer (`*alpha`) or copying it to the device: it is a plain `float` argument.
- `fmaf` rounds once instead of twice, so results can differ from PyTorch in the last bit. The tolerance allows it.

#### Follow-up answers

- **Your SAXPY reaches 60% of the copy bandwidth. What would you check first?** First the measurement: is `N` far larger than L2, and are launch and synchronization included? Then the launch: enough blocks to fill every SM. Then the instruction count: `float4` loads or a grid-stride loop put more bytes in flight per thread.
- **Why does an in-place write to `y` still cost a full read and a full write?** Every sector of `y` must be read, because its old value is an input, and written back in full. Sharing the address saves memory space, not traffic: 4 bytes for `x`, 4 for the read of `y` and 4 for its write.
- **How would you overlap a host-to-device copy of the next chunk with this kernel? (Streams and pinned memory.)** Use two buffers and two streams. While the kernel works on chunk `i` in one stream, `cudaMemcpyAsync` fills the other buffer with chunk `i + 1` from pinned host memory. Events order each kernel after its own copy. Without pinned memory the copy goes through a staging buffer and may block the host.
