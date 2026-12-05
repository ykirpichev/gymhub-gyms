# MoE grouped matmul

**Level:** hard   **Teaches:** grouping work in PyTorch on the host side, a tile table, gathered row pointers

The Triton version of the CUDA kernels lab's [MoE grouped matmul](#/gym/gpu/moe_matmul): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

A mixture-of-experts layer has `E` expert weight matrices. A router has already picked one expert for each token. Multiply each token's row of `X` by its expert's matrix and write the result to the token's row of `Y`.

Do `matmul` first. This is the kernel at the heart of Mixtral, DeepSeek and other MoE models.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `T × K` | input |
| `expert` | float32 tensor | `T` | input |
| `W` | float32 tensor | `E × K × N` | input |
| `Y` | float32 tensor | `T × N` | output |
| `T` | int |  | size |
| `E` | int |  | size |
| `K` | int |  | size |
| `N` | int |  | size |

`expert` holds whole numbers in `[0, E)` stored as floats. All arrays are row-major: `W[e, k, n]` is at `W[(e * K + k) * N + n]`. An expert may get no tokens, and the routing in the benchmark is skewed: expert 0 gets about 60% of the tokens.

## Formula

```
e       = expert[t]
Y[t, n] = sum over k of X[t, k] * W[e, k, n]
```

## Example

```
X = [[1, 2],      expert = [1, 0, 1]      W[0] = [[1, 0],      W[1] = [[0, 1],
     [3, 4],                                      [0, 1]]              [1, 0]]
     [5, 6]]

token 0 uses W[1]: [2, 1]
token 1 uses W[0]: [3, 4]
token 2 uses W[1]: [6, 5]
Y = [[2, 1], [3, 4], [6, 5]]
```

## How to think about it in Triton

Group the tokens by expert in `solve` with a few PyTorch calls, then build a table with one entry per row tile of each expert's group: the expert, the first position and the end of its group. One program per entry and column block loads its token ids, uses them as row pointers into `X` and `Y`, and runs a small matmul against that expert's `W`.

## Beat torch.compile

`torch.compile` cannot fuse a loop whose shapes depend on the routing, so the baseline here is the usual PyTorch loop of one matmul per expert. One grouped launch beats it clearly when there are many experts or few tokens each.

`gpu-gym bench moe_matmul` times your kernel and the baseline on the same inputs and prints the ratio.
