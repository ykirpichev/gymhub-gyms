#### The idea
A gather: row `i` of the output is a copy of row `ids[i]` of the table. Give each token a block and let its threads
copy the `D` values of the row, so reads and writes are both contiguous.

#### A solution
```cuda
__global__ void embedding_kernel(const float* ids, const float* table, float* out, int D) {
    int i = blockIdx.x;
    const float* src = table + (size_t)(int)ids[i] * D;
    float* dst = out + (size_t)i * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

extern "C" void solve(const float* ids, const float* table, float* out, int N, int V, int D) {
    embedding_kernel<<<N, 128>>>(ids, table, out, D);
    cudaDeviceSynchronize();
}
```

#### What it costs
`8ND` bytes (read a row, write a row): a pure copy, memory-bound. Copying with `float4` cuts the instruction count by
four, but on a Jetson Orin it changes nothing (4.2 ms both ways): the copy already waits for memory. One thread per token takes
63 ms there. Repeated ids hit L2, so the real read traffic can be lower.

#### Pitfalls
- Indexing `table` with the float directly: convert with `(int)ids[i]` first.
- `int` overflow in `ids[i] * D` for large tables; do the multiply in `size_t`.
- One thread per token copying a whole row in a loop: each warp then reads 32 different rows at once, uncoalesced.

#### Follow-up answers

- **Map threads so a warp copies one row with coalesced loads. What if the row is 4096 floats?** One block per token: thread `t` copies columns `t`, `t + 256`, and so on, so each warp moves 32 consecutive floats. A 4096-float row is then 16 rounds per thread, or 4 with `float4`. If there are few tokens and very long rows, split each row over several blocks.
- **Write the backward. Why does it need atomics or a sort when token ids repeat?** The backward adds each output row's gradient to its table row. Two tokens with the same id update the same row at the same time, so a plain `+=` loses updates. Use `atomicAdd`, or sort the tokens by id and sum each run of equal ids, which is also deterministic.
- **How is a vocabulary of 150K tokens split across GPUs in tensor parallelism?** Each GPU stores a contiguous range of rows. It looks up the ids in its range, writes zeros for the others, and an all-reduce sums the partial outputs. At the output layer each GPU computes the logits of its own slice of the vocabulary.
