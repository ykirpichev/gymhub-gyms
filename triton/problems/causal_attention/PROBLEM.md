# Causal flash attention

**Level:** hard   **Teaches:** flash attention: tiles of queries, a loop over keys, the online softmax, a causal mask

The Triton version of the CUDA kernels lab's [Causal flash attention](#/gym/gpu/causal_attention): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Compute self-attention for `H` heads where each token may only attend to itself and earlier tokens. This is what a decoder-only language model runs in every layer during training and prefill. It is `torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)` on float32.

Do `attention` first. This exercise adds heads and a causal mask, and the benchmark rewards a kernel that never touches the masked half.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `Q` | float32 tensor | `H × L × d` | input |
| `K` | float32 tensor | `H × L × d` | input |
| `V` | float32 tensor | `H × L × d` | input |
| `O` | float32 tensor | `H × L × d` | output |
| `H` | int |  | size |
| `L` | int |  | size |
| `d` | int |  | size |

Row `i` of head `h` starts at `Q[(h * L + i) * d]`, and the same for `K`, `V` and `O`. `d` is at most 128.

## Formula

```
For each head separately:

```
S[i, j] = (sum over k of Q[i, k] * K[j, k]) / sqrt(d)      for j <= i
S[i, j] = -infinity                                         for j > i
P[i, :] = softmax(S[i, :])
O[i, k] = sum over j of P[i, j] * V[j, k]
```

Row 0 attends only to itself, so `O[0] = V[0]`.
```

## Example

```
H = 1, L = 2, d = 2
Q = [[1, 0],     K = [[1, 0],     V = [[1, 2],
     [0, 2]]          [0, 1]]          [3, 4]]

row 0 sees key 0 only:         O[0] = V[0] = [1, 2]
row 1 sees keys 0 and 1:       S = [0, 1.4142]    P = [0.1956, 0.8044]
                               O[1] = 0.1956 * [1, 2] + 0.8044 * [3, 4] = [2.6089, 3.6089]
```

## How to think about it in Triton

One program per tile of query rows and head. Loop over key tiles up to the diagonal: scores `q k^T * scale`, the causal mask, an online softmax that rescales the running sum and output when the maximum grows, and `p v` into the accumulator. Divide by the running sum at the end. The `L × L` score matrix never exists in memory.

## Beat torch.compile

`torch.compile` lowers `scaled_dot_product_attention` to PyTorch's fused attention kernels, which are hard to beat in FP32. Getting within reach of them, and far ahead of an explicit softmax over the full matrix, is the goal.

`gpu-gym bench causal_attention` times your kernel and the baseline on the same inputs and prints the ratio.
