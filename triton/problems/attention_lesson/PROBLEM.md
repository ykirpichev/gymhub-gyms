# Lesson: flash attention in Triton

Attention computes `O = softmax(Q Kᵀ · scale) V` for every head. Written as three PyTorch ops, it stores the `N × N`
score matrix in memory and reads it back, which makes it memory-bound and quadratic in memory. Flash attention never
writes the scores: each program keeps a block of queries in registers and streams the keys and values past it.

## The loop

One program handles `BLOCK_M` query rows of one head. It loads `Q` once, then for each block of `BLOCK_N` keys:

1. `s = tl.dot(q, tl.trans(k)) * scale`, a `BLOCK_M × BLOCK_N` tile of scores, in registers;
2. update the running row max `m` and rescale what was accumulated so far;
3. `p = exp(s − m)`, add its row sums into `l`, and `acc += tl.dot(p, v)`.

At the end, `O = acc / l`. The scores never leave the chip.

```python
m = tl.full((BLOCK_M,), float("-inf"), tl.float32)
l = tl.zeros((BLOCK_M,), tl.float32)
acc = tl.zeros((BLOCK_M, D), tl.float32)
for start in range(0, n_keys, BLOCK_N):
    k = tl.load(...)                                   # BLOCK_N x D
    v = tl.load(...)
    s = tl.dot(q, tl.trans(k)) * scale
    m_new = tl.maximum(m, tl.max(s, axis=1))
    alpha = tl.exp(m - m_new)                          # rescale the old sums
    p = tl.exp(s - m_new[:, None])
    l = l * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    m = m_new
out = acc / l[:, None]
```

## The online softmax, again

This is the running-max trick from the row kernels, applied to a whole tile of rows at once. When a new block raises a
row's max from `m` to `m'`, everything accumulated under the old max is too large by `exp(m' − m)`, so `l` and `acc`
are multiplied by `alpha = exp(m − m')`. The result is exact.

## Causal masking per tile

With a causal mask, query `i` sees keys `j <= i`. Tiles fall into three kinds:

| Tile | What to do |
| ---- | ---------- |
| entirely below the diagonal | no mask needed |
| crossing the diagonal | `s = tl.where(q_idx[:, None] >= k_idx[None, :], s, float("-inf"))` |
| entirely above | skip it: stop the loop at the diagonal |

Stopping the loop at `(pid_m + 1) * BLOCK_M` halves the work. A row whose every score in a tile is masked gets
`exp(-inf − m) = 0`, which is safe as long as `m` is finite. It is: the first key block holds key 0, which every
query may see.

## FP16 and exp2

In FP16, `q`, `k`, `v` and `p` feed `tl.dot` on Tensor Cores with FP32 accumulation; cast `p` to FP16 before the second
dot. Many implementations fold `log2(e)` into `scale` and use `tl.exp2`, which maps to a single hardware instruction.

## Choosing blocks

`BLOCK_M = 64` or `128`, `BLOCK_N = 32` to `128`, with the head dimension `D` (64 or 128) as a constexpr. Larger
`BLOCK_M` reuses each loaded key and value across more queries but needs more registers for `acc`. Autotune over a few
pairs, with `num_warps` 4 or 8 and `num_stages` 2 or 3.

## Against torch.compile

`torch.compile` usually dispatches `scaled_dot_product_attention` to a FlashAttention or memory-efficient kernel, a
very strong baseline. Reaching it at all in Triton is the achievement here; the bench tells you how close you are.

## Exercises in this track

[Causal flash attention](#/gym/triton/causal_attention) and
[FP16 causal attention on Tensor Cores](#/gym/triton/attention_fp16). The CUDA course's
[capstone projects](#/gym/cuda/projects_lesson) work through the same algorithm in CUDA.

## Further reading

- [Triton tutorials: fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html),
  forward and backward.
- Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
  (2022), and Dao, [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023) for the loop order used here.
- Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018).
