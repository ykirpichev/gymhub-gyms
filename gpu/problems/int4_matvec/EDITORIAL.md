#### The idea
One warp per row. Each lane takes 8 neighbouring weights, one 32-bit word, so a warp covers 256 weights in a step and all its
loads go to neighbours.

#### A solution
```cuda
#include <cstdint>

__device__ float warp_sum(float v) {              // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Eight weights packed in one 32-bit word, times eight floats.
__device__ float dot8(unsigned w, float4 a, float4 b) {
    return ((int)(w & 15) - 8) * a.x + ((int)(w >> 4 & 15) - 8) * a.y +
           ((int)(w >> 8 & 15) - 8) * a.z + ((int)(w >> 12 & 15) - 8) * a.w +
           ((int)(w >> 16 & 15) - 8) * b.x + ((int)(w >> 20 & 15) - 8) * b.y +
           ((int)(w >> 24 & 15) - 8) * b.z + ((int)(w >> 28) - 8) * b.w;
}

// One warp per row. Each lane takes 8 neighbouring weights, so a warp covers 256 in one step.
__global__ void int4_kernel(const uint8_t* W, const float* scale, const float* x, float* y, int M, int N) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= M) return;                         // the same for the whole warp
    const unsigned* w = (const unsigned*)(W + (size_t)row * (N / 2));
    const float* s = scale + (size_t)row * (N / 32);
    const float4* v = (const float4*)x;
    float acc = 0.0f;
    for (int i = lane; i < N / 8; i += 32)
        acc += s[i / 4] * dot8(w[i], v[2 * i], v[2 * i + 1]);     // four lanes share a group and its scale
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

extern "C" void solve(const uint8_t* W, const float* scale, const float* x, float* y, int M, int N) {
    int4_kernel<<<(M + 7) / 8, 256>>>(W, scale, x, y, M, N);      // 8 warps, so 8 rows, per block
    cudaDeviceSynchronize();
}
```

#### What it costs
For 8192 × 8192 weights: 32 MiB of weights and 8 MiB of scales. On a Jetson Orin it takes about 2.4 ms, more than 30 times faster
than PyTorch, which has to unpack the whole matrix into floats first.

How many weights should a lane take? Times on the same Jetson:

| Per lane and step | Time |
| --- | --- |
| 1 weight | 4.3 ms |
| 8 weights, one 32-bit word | 2.4 ms |
| 32 weights, one 16-byte load | 7.3 ms |

The last one needs the fewest instructions and is still the slowest. Its lanes are a whole group apart, so at any moment they
load values of `x` that are 128 bytes apart, and every lane touches a cache line of its own. The weights were never the problem.

#### Pitfalls
- Swapping the two halves of a byte. The example catches it.
- Shifting a signed `int`: the top weight of a word is then sign-extended. Use `unsigned` until after the mask.
- Subtracting 8 from the packed byte instead of from each half: the subtraction borrows across the halves.
- Applying one scale per row out of habit from `int8_matvec`.

#### Follow-up answers

- **How many bits per weight does this format really use? What would groups of 128 change?** 4 bits for the weight and 32 / 32 = 1 bit for its share of the scale, so 5. Groups of 128 bring that to 4.25, and FP16 scales halve the overhead again. The price is a coarser scale: one outlier now affects 128 weights.
- **Is your kernel limited by memory or by arithmetic? How can you tell from the bench?** Compare the reported GB/s with the copy peak. Close to the peak means memory. Far below it, as here on a Jetson Orin with a third of the peak, means that the threads wait for something else: arithmetic, scattered loads, or too few loads in flight. To tell these apart, remove the arithmetic for a moment and only add the loaded words: if the time drops a lot, it was the arithmetic.
- **Why do these formats have one scale per group and not one per matrix?** With 16 levels, the largest weight decides the step size for everything that shares its scale. One large weight in a matrix would push most others to 0. In a group of 32 the damage stays local.
