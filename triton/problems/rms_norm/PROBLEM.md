# RMSNorm

**Level:** medium   **Teaches:** a row reduction followed by an elementwise pass, keeping the row in registers

The Triton version of the CUDA kernels lab's [RMSNorm](#/gym/gpu/rms_norm): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

For each row of `X`, divide by the row's root mean square, then multiply column `c` by `weight[c]`. This is the normalization used in Llama, Mistral, Qwen and most recent language models. It is layer norm without the mean and without the bias.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `rows × cols` | input |
| `weight` | float32 tensor | `cols` | input |
| `Y` | float32 tensor | `rows × cols` | output |
| `rows` | int |  | size |
| `cols` | int |  | size |
| `eps` | float |  | scalar |

Row-major: element `(r, c)` is at `X[r * cols + c]`.

## Formula

```
For each row `r`:

```
ms      = (1 / cols) * sum over c of X[r, c]^2
Y[r, c] = X[r, c] / sqrt(ms + eps) * weight[c]
```
```

## Example

```
X      = [[1, 2, 3, 4]]     weight = [1, 1, 2, 0.5]     eps = 1e-6

ms     = (1 + 4 + 9 + 16) / 4 = 7.5      1 / sqrt(7.5) = 0.36515
Y      = [[0.36515, 0.73030, 2.19089, 0.73030]]
```

## How to think about it in Triton

One program per row. Load the row once, compute `tl.sum(x * x) / cols`, then scale the same registers by `rsqrt(ms + eps) * weight` and store. The row is read once and written once.

## Beat torch.compile

Eager PyTorch written as the formula launches about five kernels; `torch.compile` fuses them into one, as you will. Tie the compiled version; beat eager by several times.

`gpu-gym bench rms_norm` times your kernel and the baseline on the same inputs and prints the ratio.
