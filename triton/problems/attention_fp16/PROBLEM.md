# FP16 causal attention on Tensor Cores

**Level:** hard   **Teaches:** flash attention on Tensor Cores: FP16 operands, FP32 statistics

The Triton version of the CUDA kernels lab's [FP16 causal attention on Tensor Cores](#/gym/gpu/attention_fp16): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Compute causal self-attention for `G` independent groups (batch × heads, already flattened) with FP16 inputs and an FP16 output. This is the attention kernel an inference engine actually runs: `torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)` on `torch.float16` tensors.

Do `causal_attention` and `gemm_fp16` first. This exercise joins them: the scores `Q Kᵀ` and the output `P V` are both matrix products that belong on Tensor Cores, and the softmax between them must stay in FP32.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `Q` | float16 tensor | `G × T × d` | input |
| `K` | float16 tensor | `G × T × d` | input |
| `V` | float16 tensor | `G × T × d` | input |
| `O` | float16 tensor | `G × T × d` | output |
| `G` | int |  | size |
| `T` | int |  | size |
| `d` | int |  | size |

Row `i` of group `g` starts at `Q[(g * T + i) * d]`, and the same for `K`, `V` and `O`. In every test `T` and `d` are multiples of 16 and `d` is at most 128. All four tensors are `torch.float16`.

Results must match within `2e-3` (absolute plus relative): room for one FP16 rounding of the output, not for FP16 scores or an FP16 running sum.

## Formula

```
For each group separately:

```
S[i, j] = (sum over k of float(Q[i, k]) * float(K[j, k])) / sqrt(d)      for j <= i
S[i, j] = -infinity                                                      for j > i
P[i, :] = softmax(S[i, :])
O[i, k] = half(sum over j of P[i, j] * float(V[j, k]))
```

Row 0 attends only to itself, so `O[0] = V[0]` exactly.
```

## Example

```
G = 1, T = 2, d = 2
Q = [[1, 0],     K = [[1, 0],     V = [[1, 2],
     [0, 2]]          [0, 1]]          [3, 4]]

row 0 sees key 0 only:         O[0] = V[0] = [1, 2]
row 1 sees keys 0 and 1:       S = [0, 1.4142]    P = [0.1956, 0.8044]
                               O[1] = [2.609, 3.609]   (rounded to FP16)
```

(The tests use multiples of 16; the example is small to read.)

## How to think about it in Triton

Start from `causal_attention` and switch to FP16 operands. Both `tl.dot` calls take FP16 blocks and return FP32: the scores, and `p.to(tl.float16) @ v`. Keep `m`, `l` and the accumulator in FP32 and convert to FP16 only in the final store. `T` and `d` are multiples of 16, so with block sizes that divide them no masks are needed.

## Beat torch.compile

PyTorch's FP16 `scaled_dot_product_attention` is FlashAttention-class. A clean Triton kernel reaches a large share of it; the Triton fused-attention tutorial shows the remaining tricks (pipelining, causal block splitting).

`gpu-gym bench attention_fp16` times your kernel and the baseline on the same inputs and prints the ratio.
