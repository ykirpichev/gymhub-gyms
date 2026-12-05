# LayerNorm backward

**Level:** hard   **Teaches:** backward passes, reductions along rows and along columns in one kernel, partial sums

## Task

Compute the gradients of layer norm, given the forward input `X`, the incoming gradient `dY`, the scale `gamma`, and the per-row `mean` and `rstd = 1 / sqrt(var + eps)` saved by the forward pass. Write `dX` (one row per row), and `dgamma` and `dbeta`, which are sums over all rows.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `rows × cols` | input |
| `dY` | float32 tensor | `rows × cols` | input |
| `gamma` | float32 tensor | `cols` | input |
| `mean` | float32 tensor | `rows` | input |
| `rstd` | float32 tensor | `rows` | input |
| `dX` | float32 tensor | `rows × cols` | output |
| `dgamma` | float32 tensor | `cols` | output |
| `dbeta` | float32 tensor | `cols` | output |
| `rows` | int |  | size |
| `cols` | int |  | size |

## Formula

```
xhat[r, c] = (X[r, c] - mean[r]) * rstd[r]
g[r, c]    = dY[r, c] * gamma[c]
dX[r, c]   = rstd[r] * (g[r, c] - mean_c(g[r, :]) - xhat[r, c] * mean_c(g[r, :] * xhat[r, :]))
dgamma[c]  = sum over r of dY[r, c] * xhat[r, c]
dbeta[c]   = sum over r of dY[r, c]
```

## Example

```
One row, X = [1, 3], dY = [1, 0], gamma = [1, 1]: mean = 2, rstd ≈ 1 (eps aside), xhat = [-1, 1]
mean(g) = 0.5, mean(g * xhat) = -0.5
dX ≈ [1 - 0.5 - 0.5, 0 - 0.5 + 0.5] = [0, 0]   dgamma = [-1, 0]   dbeta = [1, 0]
```

## How to think about it in Triton

`dX` is a row reduction like the forward pass: one program can own whole rows. `dgamma` and `dbeta` are reductions down the columns, across every row. Doing both in one kernel means each program keeps a running `dgamma` and `dbeta` for the rows it owns, writes them as one partial row, and a second small kernel sums the partial rows. Atomics on `dgamma` work too, but thousands of programs adding to the same 4096 values contend.

## Beat torch.compile

`torch.compile` generates separate reductions for `dX` and for the column sums, reading `X` and `dY` more than once. A kernel that reads them once and writes small partial sums is the way past it. This is the layout of the Triton layer-norm tutorial's backward pass.

`gpu-gym bench layer_norm_backward` times your kernel and the baseline on the same inputs and prints the ratio.
