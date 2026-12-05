#### The idea
Sort tokens by expert, one tile table, one launch of gathered small GEMMs.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def moe_matmul_kernel(x, w, y, order, tile_expert, tile_start, tile_end, K, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    tile = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    e = tl.load(tile_expert + tile).to(tl.int64)
    start = tl.load(tile_start + tile)
    end = tl.load(tile_end + tile)
    pos = start + tl.arange(0, BLOCK_M)
    row_mask = pos < end
    rows = tl.load(order + pos, mask=row_mask, other=0).to(tl.int64)  # token ids of this tile
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        kk = k + offs_k
        a = tl.load(x + rows[:, None] * K + kk[None, :], mask=row_mask[:, None] & (kk[None, :] < K), other=0.0)
        b = tl.load(w + e * K * N + kk[:, None] * N + offs_n[None, :],
                    mask=(kk[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(y + rows[:, None] * N + offs_n[None, :], acc, mask=row_mask[:, None] & (offs_n[None, :] < N))


def solve(X, expert, W, Y, T, E, K, N):
    BM, BN, BK = 32, 64, 32
    ids = expert.long()
    order = torch.argsort(ids, stable=True).to(torch.int32)
    counts = torch.bincount(ids, minlength=E)
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    tiles = (counts + BM - 1) // BM                      # row tiles per expert
    tile_expert = torch.repeat_interleave(torch.arange(E, device=X.device), tiles)
    first_tile = torch.cumsum(tiles, 0) - tiles
    within = torch.arange(int(tiles.sum()), device=X.device) - first_tile[tile_expert]
    tile_start = (starts[tile_expert] + within * BM).to(torch.int32)
    tile_end = ends[tile_expert].to(torch.int32)
    if tile_expert.numel():
        moe_matmul_kernel[(tile_expert.numel(), triton.cdiv(N, BN))](
            X, W, Y, order, tile_expert.to(torch.int32), tile_start, tile_end, K, N,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
```

#### What it costs
`2TKN` FLOPs; each expert's `W` is read once per row tile of its group.

#### Against torch.compile
One launch instead of `E` launches, with no padding.

#### Pitfalls
- Masks for partial tiles.
- TF32 in `tl.dot`: pass `input_precision="ieee"`.
