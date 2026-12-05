# Fused SwiGLU

**Level:** easy   **Teaches:** 2D grids over rows and column blocks, reading two halves of a row

The Triton version of the CUDA kernels lab's [Fused SwiGLU](#/gym/gpu/swiglu): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

The feed-forward block of Llama-style models computes a gate and an "up" projection with one matrix multiply, so they arrive packed side by side in one matrix. Each row of `X` holds `cols` gate values followed by `cols` up values. Write `silu(gate) * up` to `Y`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `rows × (2·cols)` | input |
| `Y` | float32 tensor | `rows × cols` | output |
| `rows` | int |  | size |
| `cols` | int |  | size |

Row-major: the gate for `(r, c)` is `X[r * 2 * cols + c]` and the up value is `X[r * 2 * cols + cols + c]`.

## Formula

```
silu(g) = g / (1 + exp(-g))
Y[r, c] = silu(X[r, c]) * X[r, cols + c]
```

## Example

```
X = [[ 0, 1,   2, 3],          gate = [[ 0, 1],    up = [[2, 3],
     [-1, 2, 0.5, 4]]                  [-1, 2]]          [0.5, 4]]

silu(gate) = [[ 0,       0.7311],
              [-0.2689,  1.7616]]
Y          = [[ 0,       2.1932],
              [-0.1345,  7.0464]]
```

## How to think about it in Triton

Each row of `X` holds the gate in its first `cols` values and the up projection in its second `cols`. A 2D grid `(rows, cdiv(cols, BLOCK))` gives each program a block of one row: load the gate and the up value, compute `silu(g) * u`, store.

## Beat torch.compile

Eager `F.silu(g) * u` is two kernels and one temporary. `torch.compile` fuses them; so do you. Tie it.

`gpu-gym bench swiglu` times your kernel and the baseline on the same inputs and prints the ratio.
