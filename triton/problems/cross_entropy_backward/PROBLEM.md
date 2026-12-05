# Cross-entropy backward

**Level:** medium   **Teaches:** a two-pass row kernel over a vocabulary-sized row, writing the gradient without materializing the softmax

## Task

For the mean cross-entropy loss over `rows` rows, write the gradient with respect to the logits: the softmax of each row, minus one at the target, divided by `rows`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `logits` | float32 tensor | `rows × V` | input |
| `targets` | int32 tensor | `rows` | input |
| `dlogits` | float32 tensor | `rows × V` | output |
| `rows` | int |  | size |
| `V` | int |  | size |

## Formula

```
p[r, v]       = exp(logits[r, v]) / sum over u of exp(logits[r, u])
dlogits[r, v] = (p[r, v] - (v == targets[r] ? 1 : 0)) / rows
```

## Example

```
logits = [[0, 0, 0], [1, 2, 3]]   targets = [1, 2]   rows = 2
dlogits ≈ [[0.1667, -0.3333, 0.1667], [0.0450, 0.1224, -0.1674]]
```

## How to think about it in Triton

A row of 50,000 logits does not fit in one block. First pass: loop over the row in chunks with an online max and sum of exponentials, as in `cross_entropy`. Second pass: loop again and write `exp(x - max) / sum / rows`, subtracting `1 / rows` in the target's column. The logits are read twice and the gradient written once.

## Beat torch.compile

`torch.compile` writes the softmax and then applies the one-hot correction, or reads the logits more times than needed. Two reads and one write is the floor for an unfused kernel; the fused forward-and-backward kernels in Liger and similar libraries go further by never writing the logits at all.

`gpu-gym bench cross_entropy_backward` times your kernel and the baseline on the same inputs and prints the ratio.
