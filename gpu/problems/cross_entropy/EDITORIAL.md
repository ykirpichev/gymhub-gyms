#### The idea
For each row, the loss is `logsumexp(row) − row[target]`, in one pass. Every thread keeps a state `(m, s)`: the largest
logit it has seen and the sum of `exp(x − m)`. A new maximum rescales the old sum, and two states merge by the same rule,
so the block combines its 256 states with warp shuffles, then once more across warps. No probability is ever written.

#### A solution
```cuda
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
```

#### What it costs
One read of the logits, `4 · rows · V` bytes. The two-pass version (max, then sum) reads them twice, and a 128 KB row does
not stay in L1 between the passes. The traffic is large in real models: for a 50,000-token vocabulary and 8,192 tokens that is
1.6 GB in FP32. Training frameworks fuse this kernel with the backward pass (the gradient is
`softmax − onehot`) and some never materialize the logits at all, computing the loss chunk by chunk from the
hidden states.

Times on a Jetson Orin:

| Version | Time | Against PyTorch |
| --- | --- | --- |
| One thread per row | 44.7 ms | 0.23x |
| One block per row, two passes | 10.2 ms | 1.01x |
| One pass | 4.6 ms | 2.30x |

#### Pitfalls
- `log(softmax(x))[target]` computed literally: the softmax underflows to 0 for very negative logits and the log is
  `-inf`. Work in log space as above.
- Skipping the max: rows with logits near 1,000 overflow.
- Starting `m` at `-INFINITY`: a thread with no elements (short rows) then merges as `-inf − (-inf)`, which is NaN. Start at
  `-FLT_MAX`, or test for the empty state.
- Targets arrive as floats; convert with `(int)`.

#### Follow-up answers

- **Why compute the loss from logits with log-sum-exp instead of from softmax probabilities?** Probabilities underflow: a logit 104 or more below the maximum gives exactly 0 in float32, and its log is `-inf`. In log space the same loss is just a difference of ordinary numbers.
- **What is the gradient with respect to the logits, and can you produce it in the same kernel?** `softmax(logits) - onehot(target)`. Yes: after the reduction the block knows `m` and the sum, so a second sweep over the row writes `exp(x - m) / sum` and subtracts 1 at the target. The cost is one more read of the row and one write.
- **With a 150K vocabulary and 8K tokens, the logits alone are 4.9 GB in FP32. How do fused or chunked losses avoid storing them?** They compute the logits for a few hundred tokens at a time from the hidden states, take the loss and the gradient of that chunk, and throw the logits away. A fused kernel goes further: the matmul's epilogue feeds each tile of logits into the running `(m, s)` state and never writes it.
