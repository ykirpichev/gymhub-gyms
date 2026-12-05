#### The idea
The causal flash-attention loop with FP16 `tl.dot`s and FP32 statistics.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def attention_fp16_kernel(q, k, v, o, T, d, scale,
                          BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    qt = tl.num_programs(0) - 1 - tl.program_id(0)
    base = tl.program_id(1).to(tl.int64) * T * d
    offs_n = qt * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    qb = tl.load(q + base + offs_n[:, None] * d + offs_d[None, :])           # FP16
    m_i = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    for start in range(0, (qt + 1) * BLOCK_N, BLOCK_M):
        offs_m = start + tl.arange(0, BLOCK_M)
        kb = tl.load(k + base + offs_m[:, None] * d + offs_d[None, :])
        vb = tl.load(v + base + offs_m[:, None] * d + offs_d[None, :])
        s = tl.dot(qb, tl.trans(kb)) * scale                                 # FP16 x FP16 -> FP32
        s = tl.where(offs_n[:, None] >= offs_m[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vb)          # second Tensor Core GEMM
        m_i = m_new
    tl.store(o + base + offs_n[:, None] * d + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))


def solve(Q, K, V, O, G, T, d):
    BN = 64 if T % 64 == 0 else 16
    BM = 16
    attention_fp16_kernel[(T // BN, G)](Q, K, V, O, T, d, 1.0 / d**0.5, BLOCK_N=BN, BLOCK_M=BM, BLOCK_D=d)
```

#### What it costs
`2 G T^2 d` FLOPs over the unmasked half, at Tensor Core rate.

#### Against torch.compile
A large share of PyTorch's fused FP16 attention.

#### Pitfalls
- Keeping `p` in FP32 for the second `tl.dot`: slower, and not what the hardware wants.
- Rounding the accumulator to FP16 before the division.
