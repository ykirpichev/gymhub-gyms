#### The idea
Query tiles, key loop to the diagonal, online softmax, one division at the end.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def causal_attention_kernel(q, k, v, o, L, d, scale,
                            BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    qt = tl.num_programs(0) - 1 - tl.program_id(0)  # longest query tiles first
    base = tl.program_id(1).to(tl.int64) * L * d
    offs_n = qt * BLOCK_N + tl.arange(0, BLOCK_N)   # query rows
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d[None, :] < d
    qb = tl.load(q + base + offs_n[:, None] * d + offs_d[None, :], mask=(offs_n[:, None] < L) & d_mask, other=0.0)
    m_i = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    for start in range(0, (qt + 1) * BLOCK_N, BLOCK_M):
        offs_m = start + tl.arange(0, BLOCK_M)          # key rows
        kv_mask = (offs_m[:, None] < L) & d_mask
        kb = tl.load(k + base + offs_m[:, None] * d + offs_d[None, :], mask=kv_mask, other=0.0)
        vb = tl.load(v + base + offs_m[:, None] * d + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(qb, tl.trans(kb), input_precision="ieee") * scale
        s = tl.where((offs_n[:, None] >= offs_m[None, :]) & (offs_m[None, :] < L), s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, vb, input_precision="ieee")
        m_i = m_new
    tl.store(o + base + offs_n[:, None] * d + offs_d[None, :], acc / l_i[:, None], mask=(offs_n[:, None] < L) & d_mask)


def solve(Q, K, V, O, H, L, d):
    BN, BM = 32, 32
    BD = max(16, triton.next_power_of_2(d))
    causal_attention_kernel[(triton.cdiv(L, BN), H)](Q, K, V, O, L, d, 1.0 / d**0.5,
                                                    BLOCK_N=BN, BLOCK_M=BM, BLOCK_D=BD)
```

#### What it costs
About `2 H L^2 d` FLOPs (half of full attention) and one read of `Q`, `K`, `V` per query tile.

#### Against torch.compile
Within reach of PyTorch's fused FP32 attention.

#### Pitfalls
- TF32 in either `tl.dot`.
- Key columns past `L` in the last tile.
- Dividing by `l` inside the loop.
