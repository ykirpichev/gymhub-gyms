#### The idea
Each pair `(i, i + D/2)` of each head of each token is rotated by an angle that depends only on the token and `i`.
One thread per pair: `T × H × D/2` threads, each reading two values and one `cos`/`sin` pair, writing two values.

#### A solution
```cuda
__global__ void rope_kernel(const float* X, const float* cosT, const float* sinT, float* Y,
                            int T, int H, int D) {
    int half = D / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * H * half) return;
    int i = idx % half;
    size_t th = idx / half;                    // token * H + head
    int t = th / H;
    const float* x = X + th * D;
    float a = x[i], b = x[i + half];
    float c = cosT[(size_t)t * half + i], s = sinT[(size_t)t * half + i];
    Y[th * D + i] = a * c - b * s;
    Y[th * D + i + half] = b * c + a * s;
}

extern "C" void solve(const float* X, const float* cos, const float* sin, float* Y, int T, int H, int D) {
    size_t pairs = (size_t)T * H * (D / 2);
    rope_kernel<<<(pairs + 255) / 256, 256>>>(X, cos, sin, Y, T, H, D);
    cudaDeviceSynchronize();
}
```

#### What it costs
8 bytes per element of `X` plus the tables, which every head of a token shares (cache hits). Memory-bound, and in
practice fused into the QKV projection or the attention kernel.

Times on a Jetson Orin:

| Version | Time | Against PyTorch |
| --- | --- | --- |
| Heads change fastest | 39.7 ms | 0.96x |
| `i` changes fastest | 9.6 ms | 4.10x |

Both kernels do the same arithmetic and read the same values. Only the order of the threads differs.

#### Pitfalls
- Pairing neighbours `(2i, 2i + 1)`: that is the other RoPE layout (GPT-J style). This one is "rotate half".
- The sign: `a·c − b·s` for the first half, `b·c + a·s` for the second.
- Indexing the tables by head: all heads of a token share the same angles.

#### Follow-up answers

- **Interleaved pairs `(2i, 2i+1)` or split halves `(i, i + d/2)`? How do you know which a model uses?** Both rotate by the same angles and are related by a permutation of the features, so a model works only with the layout its weights were trained or converted for. Look at the reference code: `rotate_half` with a split means halves, a reshape to `(..., 2)` means neighbours. A quick test on one known vector settles it.
- **Compute `sin` and `cos` in the kernel or read them from a table? What does each cost?** The table costs 8 bytes per `(token, pair)`, but all heads share it, so it is mostly cache hits. Computing needs a `sincosf` per pair, tens of instructions, which matters only when the kernel is no longer memory-bound. The table also guarantees the same angles as the reference.
- **Fuse RoPE into the QKV projection or into attention. Which is easier, and why?** The projection is easier for loads and stores: rotate in its epilogue just before the write, and no extra traffic is needed. Its difficulty is that `i` and `i + D/2` must be in the same tile. Inside attention, you rotate the query and key tiles after loading them, but keys are loaded once per query tile, so the work repeats.
