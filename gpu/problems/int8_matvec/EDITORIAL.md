#### The idea
`matvec` with 1-byte weights. Batch-1 decoding is memory-bound on the weights, so reading 1 byte per weight instead of
2 (FP16) or 4 (FP32) is the whole gain. The structure stays the same: one warp per output row, accumulate
`float(w) · float(x)` in FP32, apply the row's scale once at the end.

What changes is the load. A lane that reads one `int8_t` at a time moves 32 bytes per warp instruction. Reading 16 weights
as one `uint4` moves 512, and the bytes are unpacked in registers.

#### A solution
```cuda
#include <cstdint>
#include <cuda_fp16.h>

__device__ float warp_sum(float v) {          // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Four weights packed in w times four halves packed in two 32-bit words.
__device__ float dot4(unsigned int w, unsigned int x01, unsigned int x23) {
    __half2 a = *reinterpret_cast<__half2*>(&x01), b = *reinterpret_cast<__half2*>(&x23);
    return (float)(int8_t)(w) * __low2float(a) + (float)(int8_t)(w >> 8) * __high2float(a) +
           (float)(int8_t)(w >> 16) * __low2float(b) + (float)(int8_t)(w >> 24) * __high2float(b);
}

// One warp per row.
__global__ void int8_matvec_kernel(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= N) return;
    const int8_t* w = W + (size_t)row * K;
    float s = 0.0f;
    if (K % 16 == 0) {                        // rows are 16-byte aligned: 16 weights per load
        const uint4* w16 = reinterpret_cast<const uint4*>(w);
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        for (int k = lane; k < K / 16; k += 32) {
            uint4 q = w16[k], lo = x8[2 * k], hi = x8[2 * k + 1];
            s += dot4(q.x, lo.x, lo.y) + dot4(q.y, lo.z, lo.w) + dot4(q.z, hi.x, hi.y) + dot4(q.w, hi.z, hi.w);
        }
    } else {
        for (int k = lane; k < K; k += 32) s += (float)w[k] * __half2float(x[k]);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = scale[row] * s;
}

extern "C" void solve(const int8_t* W, const float* scale, const __half* x, float* y, int N, int K) {
    int8_matvec_kernel<<<(N + 7) / 8, 256>>>(W, scale, x, y, N, K);      // 8 warps, so 8 rows, per block
    cudaDeviceSynchronize();
}
```

#### What it costs
`N · K` bytes of weights dominate. `x` is re-read by every row, 2 bytes per weight, but it is small and comes from cache;
staging it in shared memory as FP32 once per block is the next thing to try. On a Jetson Orin one weight per load takes 3.5 ms.
Loads of 4, 8 and 16 weights all take 2.4 to 2.5 ms, so the first step matters and the rest does not. If the input is quantized too, the `__dp4a`
intrinsic does four int8 multiply-adds into an int32 in one instruction.

#### Pitfalls
- Applying the scale per element inside the loop: correct but wasted multiplies; it factors out of the sum.
- Accumulating in FP16: overflow and rounding for long rows.
- Treating `W` as unsigned: it is signed int8. When you unpack a word, cast each byte to `int8_t` before converting to float.
- Vector loads on rows that do not start on a 16-byte boundary: undefined behaviour. The `K % 16` test guards against it.

#### Follow-up answers

- **Why does int8 storage speed up batch-1 decoding, but not a large-batch prefill?** At batch 1 each weight is read for a single multiply-add, so time follows bytes, and halving the bytes nearly halves the time. In a large-batch prefill the same weight serves many tokens, the kernel is compute-bound, and converting int8 to FP16 only adds work.
- **How would you change the kernel for int4 weights packed two per byte, with a scale per group of 128?** Load 16 bytes as before, which are now 32 weights, and split each byte into two sign-extended nibbles. Keep a partial sum per group of 128 columns, multiply it by that group's scale, then add it to the row's total. Aligning the groups with the lanes' strides keeps this to one extra multiply per group and lane.
- **Where would you apply a zero point for asymmetric quantization, and what does it cost per element?** It factors out: `sum (w - z) x = sum w x - z · sum x`. Compute `sum x` once for the whole call, then correct each row with one multiply and one subtraction, so the cost per element is zero. With a zero point per group you need one `sum x` per group.
- **At what batch size would you switch from this GEMV to a GEMM kernel?** As soon as there are a few vectors to process together, because one sweep over the weights then serves them all and the time per token falls almost linearly. It keeps falling until the kernel is compute-bound. For 1 byte per weight, 1000 TFLOP/s and 3 TB/s, that is near batch `1000 / (2 × 3)`, about 170.
