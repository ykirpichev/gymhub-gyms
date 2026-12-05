# Rotary embeddings (RoPE)

**Level:** medium   **Teaches:** broadcasting a small table over a 2D block, paired loads

The Triton version of the CUDA kernels lab's [Rotary embeddings (RoPE)](#/gym/gpu/rope): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Rotary position embeddings tell attention where each token sits by rotating its query and key vectors. Feature `i` of a head is paired with feature `i + D/2`, and each pair is rotated by an angle that depends on the token's position `t` and on `i`. The angles are precomputed: you get their cosines and sines as tables. Apply the rotation to every head of every token.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `T × H × D` | input |
| `cos` | float32 tensor | `T × D/2` | input |
| `sin` | float32 tensor | `T × D/2` | input |
| `Y` | float32 tensor | `T × H × D` | output |
| `T` | int |  | size |
| `H` | int |  | size |
| `D` | int |  | size |

`T` is the number of tokens, `H` the number of heads and `D` the head size, which is even. Element `(t, h, d)` of `X` is at `X[(t * H + h) * D + d]`. Entry `(t, i)` of the tables is at `cos[t * (D / 2) + i]`. All heads of a token share the same angles.

## Formula

```
For every `t`, `h` and `i` in `[0, D/2)`, with `a = X[t, h, i]`, `b = X[t, h, i + D/2]`, `c = cos[t, i]` and `s = sin[t, i]`:

```
Y[t, h, i]       = a * c - b * s
Y[t, h, i + D/2] = b * c + a * s
```

This is the "rotate half" layout used by Llama and Hugging Face models. Some implementations pair neighbours `(2i, 2i + 1)` instead; this one does not.
```

## Example

```
T = 2, H = 1, D = 4
X   = [[[1, 2, 3, 4]],          cos = [[1,    1],     sin = [[0,    0],
       [[1, 2, 3, 4]]]                 [0.540, 1]]           [0.841, 0]]

token 0: no rotation           Y = [1, 2, 3, 4]
token 1, pair (1, 3):          1 * 0.540 - 3 * 0.841 = -1.984     3 * 0.540 + 1 * 0.841 = 2.462
token 1, pair (2, 4):          angle 0, unchanged
                               Y = [-1.984, 2, 2.462, 4]
```

## How to think about it in Triton

Give each program one token and all its heads: a 2D block of heads by half-dimension. Load the two halves of each head, load that token's `cos` and `sin` row once, and let broadcasting apply it to every head.

## Beat torch.compile

`torch.compile` fuses the slicing, multiplies and the `cat` into one kernel. Tie it at memory bandwidth.

`gpu-gym bench rope` times your kernel and the baseline on the same inputs and prints the ratio.
