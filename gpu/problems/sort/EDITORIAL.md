#### The idea
A bitonic sort: a fixed network of compare-and-swap stages, padded to a power of two. For each run length `size`, the
strides go `size / 2, size / 4, ..., 1`. A pair `(i, i + stride)` is put in ascending order when bit `size` of `i` is 0
and in descending order otherwise, so neighbouring runs come out in opposite directions, ready for the next round.

The one optimization that matters: strides below 2048 never leave an aligned chunk of 2048 elements, so one block loads
the chunk into shared memory, runs all those stages with a barrier between them, and writes it back.

#### A solution
```cuda
#define LOG_CHUNK 11
#define CHUNK (1 << LOG_CHUNK)      // 2048 floats: 8 KB of shared memory
#define THREADS (CHUNK / 2)         // one thread per pair

// Element i's partner at this stride is i + stride. Runs of `size` alternate direction: bit `size` of the
// element's global index says which way its run is sorted.
__device__ void compare_swap(float& a, float& b, bool ascending) {
    if ((a > b) == ascending) { float t = a; a = b; b = t; }
}

__device__ int first_of_pair(int t, int stride) { return 2 * stride * (t / stride) + t % stride; }

// Strides below CHUNK stay inside an aligned chunk, so one block runs them all in shared memory.
__device__ void chunk_stages(float* s, size_t base, size_t size, int first_stride) {
    for (int stride = first_stride; stride > 0; stride >>= 1) {
        int i = first_of_pair(threadIdx.x, stride);
        compare_swap(s[i], s[i + stride], ((base + i) & size) == 0);
        __syncthreads();
    }
}

// size == 0: sort the chunk from scratch (sizes 2 .. CHUNK). Otherwise: the last LOG_CHUNK strides of `size`.
__global__ void chunk_kernel(float* buf, size_t size) {
    __shared__ float s[CHUNK];
    size_t base = (size_t)blockIdx.x * CHUNK;
    int t = threadIdx.x;
    s[t] = buf[base + t];
    s[t + THREADS] = buf[base + t + THREADS];
    __syncthreads();
    if (size == 0) {
        for (int run = 2; run <= CHUNK; run <<= 1) chunk_stages(s, base, run, run / 2);
    } else {
        chunk_stages(s, base, size, CHUNK / 2);
    }
    buf[base + t] = s[t];
    buf[base + t + THREADS] = s[t + THREADS];
}

// One stride that is too long for a chunk: a full pass over global memory.
__global__ void global_step(float* buf, size_t size, size_t stride) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t i = 2 * stride * (t / stride) + t % stride;
    float a = buf[i], b = buf[i + stride];
    if ((a > b) == ((i & size) == 0)) { buf[i] = b; buf[i + stride] = a; }
}

__global__ void pad_kernel(const float* A, float* buf, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    buf[i] = i < N ? A[i] : INFINITY;
}

extern "C" void solve(const float* A, float* B, int N) {
    size_t n = CHUNK;                                   // the next power of two, at least one chunk
    while (n < (size_t)N) n *= 2;
    float* buf;
    cudaMalloc(&buf, n * sizeof(float));
    pad_kernel<<<n / 256, 256>>>(A, buf, N);
    chunk_kernel<<<n / CHUNK, THREADS>>>(buf, 0);
    for (size_t size = 2 * CHUNK; size <= n; size *= 2) {
        for (size_t stride = size / 2; stride >= CHUNK; stride /= 2)
            global_step<<<n / 512, 256>>>(buf, size, stride);
        chunk_kernel<<<n / CHUNK, THREADS>>>(buf, size);
    }
    cudaMemcpy(B, buf, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    cudaFree(buf);
}
```

#### What it costs
For 16 million elements the network has 300 stages. The chunk kernel absorbs all but 91 of them, which leaves 105 passes
over the array (91 global steps, 13 chunk passes and the first sort of the chunks) instead of 300. Two strides can share
one global pass if each thread takes 4 elements, which nearly halves the global steps again.

A **radix sort** does a fixed 4 passes for 32-bit keys, whatever `N` is, and it is what libraries use for large arrays.
You write one in `sort_pairs`. For floats it needs an order-preserving integer key: for a non-negative float set the
sign bit, for a negative one invert all bits.

```cuda
__device__ unsigned int to_key(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ float from_key(unsigned int k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
```

In production code you would call CUB, which ships with the CUDA toolkit and does all of this:

```cuda
#include <cub/cub.cuh>

extern "C" void solve(const float* A, float* B, int N) {
    void* tmp = nullptr;
    size_t bytes = 0;
    cub::DeviceRadixSort::SortKeys(tmp, bytes, A, B, N);   // first call: how much scratch?
    cudaMalloc(&tmp, bytes);
    cub::DeviceRadixSort::SortKeys(tmp, bytes, A, B, N);
    cudaFree(tmp);
    cudaDeviceSynchronize();
}
```

#### Pitfalls
- Taking the direction bit from the index inside the chunk instead of the index in the whole array: every chunk is then
  sorted the same way and the next round has nothing to merge.
- A missing `__syncthreads()` between two stages in shared memory: the next stage reads values that have not been swapped.
- Radix sort on the raw float bits as integers: negative numbers come out reversed and after the positives.
- An unstable scatter within a radix pass: the earlier passes' order is lost and the result is wrong.
- A length that is not a power of two: pad with `+INFINITY`, and copy back only the first `N` values.

#### Follow-up answers

- **Bitonic sort does O(n log² n) comparisons. Why use it on a GPU anyway?** Its comparisons do not depend on the data, so every thread always knows its partner: no scan, no scatter, no load imbalance. For a few thousand elements that fit in shared memory it is among the fastest choices. For millions, the extra `log² n` passes over memory lose to radix sort.
- **Explain one pass of a radix sort: a histogram, a scan, a scatter.** Each block counts its keys per digit value. A scan over all counts, ordered by digit and then by block, gives each block the first output slot for each of its digits. Each block then writes its keys to those slots in their original order. That stability is what lets the next pass build on this one.
- **Where does sorting appear in model code? (MoE token grouping, top-k and top-p, deduplication.)** Grouping tokens by expert in a mixture-of-experts layer, usually as a counting sort because there are few experts. Ordering candidates for top-k and top-p sampling. Deduplicating ids before an embedding update, so repeated rows are summed without atomics.
