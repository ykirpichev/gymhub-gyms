# Top-2 MoE router

**Level:** medium   **Teaches:** per-row top-k with `tl.max` and `tl.where`, writing integer and float outputs from one kernel

## Task

A mixture-of-experts router scores each token against `E` experts. For each token, write the indices of its two highest-scoring experts (highest first) and their gate weights: the softmax of the two chosen logits, so the two weights add up to one.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `logits` | float32 tensor | `T × E` | input |
| `weights` | float32 tensor | `T × 2` | output |
| `ids` | int32 tensor | `T × 2` | output |
| `T` | int |  | size |
| `E` | int |  | size |

## Formula

```
i1 = argmax over e of logits[t, e]
i2 = argmax over e != i1 of logits[t, e]
ids[t]     = [i1, i2]
weights[t] = softmax([logits[t, i1], logits[t, i2]])
```

## Example

```
logits = [[0.5, 2, -1, 1], [3, 0, 0, 1]]
ids     = [[1, 3], [0, 3]]
weights ≈ [[0.7311, 0.2689], [0.8808, 0.1192]]
```

## How to think about it in Triton

`E` is small (8 to 128), so a program can hold a 2D block of many tokens by all experts. Take the row maximum, find the first column equal to it, mask that column with `-inf`, and repeat for the second. The softmax of two values is `w1 = 1 / (1 + exp(l2 - l1))` and `w2 = 1 - w1`, which never overflows because `l2 <= l1`. Logits in the tests are distinct, so there are no ties.

## Beat torch.compile

`torch.topk` plus `torch.softmax` are two kernels under `torch.compile`, and top-k is a general routine built for any `k`. A kernel specialized to `k = 2` reads the logits once and writes 16 bytes per token.

`gpu-gym bench moe_router` times your kernel and the baseline on the same inputs and prints the ratio.
