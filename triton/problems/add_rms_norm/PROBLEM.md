# Residual add + RMSNorm

**Level:** medium   **Teaches:** fusing two operations that share a row, writing two outputs from one pass

## Task

In a transformer block the output of attention or the MLP is added to the residual stream, and the sum is normalized before the next layer. Compute `H = X + R` and write it (it is the new residual stream), then write `Y = RMSNorm(H) * weight` row by row.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `rows × cols` | input |
| `R` | float32 tensor | `rows × cols` | input |
| `weight` | float32 tensor | `cols` | input |
| `H` | float32 tensor | `rows × cols` | output |
| `Y` | float32 tensor | `rows × cols` | output |
| `rows` | int |  | size |
| `cols` | int |  | size |
| `eps` | float |  | constant |

## Formula

```
H[r, c] = X[r, c] + R[r, c]
ms[r]   = (1 / cols) * sum over c of H[r, c]^2
Y[r, c] = H[r, c] / sqrt(ms[r] + eps) * weight[c]
```

## Example

```
X = [[1, -2, 0.5, 3]]   R = [[1, 0, 1.5, -1]]   weight = [1, 1, 0.5, 2]
H = [[2, -2, 2, 2]]      ms = 4
Y = [[1, -1, 0.5, 2]]
```

## How to think about it in Triton

One program per row. Load both rows, add them, store `H`, and keep the sum in registers for the normalization: the mean of squares, then the scale. Each input is read once and each output written once: 16 bytes per element.

## Beat torch.compile

`torch.compile` fuses this pattern well, so a tie is a good result and anything below the copy peak is room to improve. Written as two steps in eager PyTorch (`H = X + R`, then RMSNorm), `H` is written and read back: about 24 bytes per element instead of 16.

`gpu-gym bench add_rms_norm` times your kernel and the baseline on the same inputs and prints the ratio.
