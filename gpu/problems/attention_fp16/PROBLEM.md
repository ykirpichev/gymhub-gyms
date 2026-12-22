# FP16 causal attention on Tensor Cores

**Level:** hard   **Teaches:** flash attention as two Tensor Core GEMMs, mixed precision inside one kernel, rescaling an accumulator that lives in fragments

**Course:** read [Capstone projects: softmax, LayerNorm, FlashAttention](#/gym/cuda/projects_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Write the attention kernel that an inference engine really runs. The task is the one from `causal_attention`: every token looks at itself and at earlier tokens. Now the inputs and the output are FP16, and the two matrix products inside it, the scores `Q Kᵀ` and the output `P V`, should run on Tensor Cores. The softmax between them must stay in FP32.

There are `G` separate groups (batch × heads, already flattened). It is `torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)` on `torch.float16` tensors.

Do `causal_attention` and `gemm_fp16` first. This exercise joins them.

## Example

```
G = 1, T = 2, d = 2
Q = [[1, 0],     K = [[1, 0],     V = [[1, 2],        all FP16
     [0, 2]]          [0, 1]]          [3, 4]]

token 0 sees only itself:
    O[0] = V[0] = [1, 2]
token 1 sees both:
    scores [0, 1.4142], weights [0.1956, 0.8044]     in FP32
    O[1] = [2.609, 3.609]                            rounded to FP16
```

The tests use multiples of 16; the example is small to read.

## Arguments

| Name | Type            | Shape       | Role   |
| ---- | --------------- | ----------- | ------ |
| `Q`  | `const __half*` | `G × T × d` | input  |
| `K`  | `const __half*` | `G × T × d` | input  |
| `V`  | `const __half*` | `G × T × d` | input  |
| `O`  | `__half*`       | `G × T × d` | output |
| `G`  | `int`           |             | size   |
| `T`  | `int`           |             | size   |
| `d`  | `int`           |             | size   |

Row `i` of group `g` starts at `Q[(g * T + i) * d]`, and the same for `K`, `V` and `O`. In every test `T` and `d` are multiples of 16 and `d` is at most 128.

Results must match within `2e-3` (absolute plus relative): room for one FP16 rounding of the output, not for FP16 scores or an FP16 running sum.

## Formula

For each group separately:

```
S[i, j] = (sum over k of float(Q[i, k]) * float(K[j, k])) / sqrt(d)      for j <= i
S[i, j] = -infinity                                                      for j > i
P[i, :] = softmax(S[i, :])
O[i, k] = half(sum over j of P[i, j] * float(V[j, k]))
```

Row 0 attends only to itself, so `O[0] = V[0]` exactly.

## How to think about it

Per query tile and key tile, flash attention does three things:

1. `S = Q_tile · K_tileᵀ`: a GEMM over `d`. `K` is stored one key per row, so, as in `linear_fp16`, the second operand is already transposed: a `col_major` B fragment loaded from `K + (g * T + j0) * d + k` with leading dimension `d`.
2. The online softmax update per query row: mask, scale, new max `m`, rescale factor `alpha = exp(m_old − m_new)`, probabilities `p = exp(s − m_new)`, running sum `l`. Keep all of it in FP32.
3. `acc = acc · alpha + P · V_tile`: a second GEMM over the key tile, into an FP32 accumulator of `tile × d`.

**Where FP16 is safe and where it is not.** `Q`, `K` and `V` arrive in FP16 and go into the Tensor Cores as they are; the products are accumulated in FP32. Probabilities are between 0 and 1, so converting `P` to FP16 for the second GEMM costs a relative error of about `2⁻¹¹` per term, inside the tolerance. The max, the running sum and the scores themselves are not safe: a sum of 2048 terms held in FP16 stops growing long before the last key.

**The awkward step.** The accumulator of step 3 wants to live in WMMA fragments across the whole key loop, but each row must be multiplied by its own `alpha` at every step, and WMMA does not say which lane holds which element. Three ways out, in order of effort:

- store the accumulator to shared memory, rescale, and reload it every step (simple, slower);
- do step 3 with ordinary FP32 arithmetic and use Tensor Cores for step 1 only (the baseline in the editorial);
- skip the rescale when it is not needed: `alpha` is exactly 1 for every row whose max did not change, which after the first few key tiles is almost every row. Check per tile whether any `alpha` differs from 1 and take the slow path only then.

A block that owns a 64-row query tile with one warp per 16 rows, staging each `K` and `V` tile in shared memory once for all four warps, is the shape to aim for. Tiles above the diagonal are never loaded; only the diagonal tile needs the mask.

## Targets

`gpu-gym bench attention_fp16` prints your TFLOP/s (counting the unmasked half only) and the time of `torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)` on the same FP16 tensors: PyTorch's fused flash attention, the kernel production code calls.

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case |
| Silver | Within 6 times the time of PyTorch's fused attention on the benchmark (`16 × 2048 × 64`) |
| Gold | Within 3 times its time |

The editorial's baseline, one warp per 16 query rows with only the scores on Tensor Cores, is bronze. Silver takes `P V` on Tensor Cores too, with the accumulator in registers; gold takes several warps per block sharing staged `K` and `V` tiles.

## In an interview

"Which parts of attention can run in half precision?" has a precise answer, and this kernel is it.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why may `P` be rounded to FP16 while `l` may not?
- How many bytes of global memory does the flash version read per query tile, compared with materializing `S`?
- With a KV cache during decoding, `T_q = 1`. Which of the two GEMMs is left, and is it still compute-bound?
