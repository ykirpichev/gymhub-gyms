#include <cuda_runtime.h>
#include <float.h>

// The state of an online log-sum-exp: the largest value so far, and the sum of exp(x - m) so far.
// The empty state is (-FLT_MAX, 0), not -INFINITY: -inf - (-inf) would be NaN when two empty states meet.
struct State { float m, s; };

__device__ void add(State& a, float x) {
    float e = expf(-fabsf(x - a.m));                // one expf on either path
    if (x > a.m) { a.s = a.s * e + 1.0f; a.m = x; } // new maximum: rescale the old sum
    else a.s += e;
}

__device__ State merge(State a, State b) {
    float m = fmaxf(a.m, b.m);
    return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m)};
}

__device__ State warp_merge(State a) {              // lane 0 ends up with the warp's state
    for (int o = 16; o > 0; o >>= 1) {
        State b = {__shfl_down_sync(0xffffffff, a.m, o), __shfl_down_sync(0xffffffff, a.s, o)};
        if (threadIdx.x % 32 < o) a = merge(a, b);
    }
    return a;
}

__global__ void ce_kernel(const float* logits, const float* targets, float* loss, int V) {
    __shared__ State part[32];
    const float* x = logits + (size_t)blockIdx.x * V;
    State a = {-FLT_MAX, 0.0f};
    if (V % 4 == 0) {                               // every row starts on a 16-byte boundary
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int j = threadIdx.x; j < V / 4; j += blockDim.x) {
            float4 v = x4[j];
            add(a, v.x); add(a, v.y); add(a, v.z); add(a, v.w);
        }
    } else {
        for (int j = threadIdx.x; j < V; j += blockDim.x) add(a, x[j]);
    }
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    a = warp_merge(a);
    if (lane == 0) part[warp] = a;
    __syncthreads();
    if (warp == 0) {
        a = lane < blockDim.x / 32 ? part[lane] : State{-FLT_MAX, 0.0f};
        a = warp_merge(a);
        if (lane == 0) loss[blockIdx.x] = a.m + logf(a.s) - x[(int)targets[blockIdx.x]];
    }
}

extern "C" void solve(const float* logits, const float* targets, float* loss, int rows, int V) {
    ce_kernel<<<rows, 256>>>(logits, targets, loss, V);
    cudaDeviceSynchronize();
}
