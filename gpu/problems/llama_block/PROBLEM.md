# Final project: a Llama block

**Level:** hard   **Teaches:** combining kernels, planning buffers, finding where a whole layer spends its time

**Course:** read [Capstone projects: softmax, LayerNorm, FlashAttention](#/gym/cuda/projects_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Build one complete layer of a Llama model out of the kernels you wrote in this lab, and race it against PyTorch.

The input `x` holds `T` tokens, each a vector of `D` numbers. The layer changes every token in two steps. First **attention** lets each token collect information from the earlier ones. Then a small network (**SwiGLU**) works on each token alone. Both steps start with a normalization, and both add their result to what was there before.

No kernel here is new. New is that you decide how they fit together: which buffers you need, in what order the kernels run, and which of them deserve your time.

## Example

The path of the data, with the shape after each step:

```
x                                     T x D
│
├─ RMSNorm ─┬─ @ Wq ─ rotate ─┐       T x D, seen as T x H x (D/H)
│           ├─ @ Wk ─ rotate ─┤
│           └─ @ Wv ──────────┴─ causal attention ─ @ Wo ─┐
└──────────────────────── + ◄─────────────────────────────┘
                          h           T x D
├─ RMSNorm ─┬─ @ Wg ─ silu ─┐         T x F
│           └─ @ Wu ─────── * ─ @ Wd ─┐
└──────────────────────── + ◄─────────┘
                          y           T x D
```

With one token (`T = 1`) the attention has only one choice, so its output is `v` itself. That makes the first test easy to check by hand.

## Arguments

| Name | Type | Shape | Role |
| --- | --- | --- | --- |
| `x` | `const float*` | `T × D` | input |
| `norm1`, `norm2` | `const float*` | `D` | input, weights of the two RMSNorms |
| `Wq`, `Wk`, `Wv`, `Wo` | `const float*` | `D × D` | input, attention weights |
| `Wg`, `Wu` | `const float*` | `D × F` | input, SwiGLU gate and up weights |
| `Wd` | `const float*` | `F × D` | input, SwiGLU down weights |
| `cos`, `sin` | `const float*` | `T × (D/H/2)` | input, rotation tables as in `rope` |
| `y` | `float*` | `T × D` | output |
| `T`, `D`, `H`, `F` | `int` | | tokens, model width, heads, SwiGLU width |

All matrices are row-major, and a product is written `n @ W`, with the tokens on the left. `H` divides `D`, and the head size `D / H` is even and at most 128. Do not change the inputs.

## Formula

```
n = RMSNorm(x, norm1)                            eps = 1e-5
q = rotate(n @ Wq)    k = rotate(n @ Wk)    v = n @ Wv
a = causal attention of q, k, v, for each head on its own
h = x + a @ Wo

n = RMSNorm(h, norm2)
y = h + (silu(n @ Wg) * (n @ Wu)) @ Wd
```

Head `i` owns columns `i * D/H` to `(i + 1) * D/H - 1` of `q`, `k`, `v` and `a`. RMSNorm, the rotation, the attention and `silu` are defined in `rms_norm`, `rope`, `causal_attention` and `swiglu`.

## How to think about it

**Layout.** After `n @ Wq` the heads of one token are next to each other: `T × H × d`. The exercise `causal_attention` has one head after another: `H × T × d`. You can move the data, or teach the attention kernel that the next row of a head is `D` floats further, not `d`. The second costs nothing.

**Buffers.** You need space for `n`, `q`, `k`, `v`, `h`, `g` and `u`. Allocate it once at the start and free it at the end. A kernel must not read a buffer that it also writes in another order, so `matmul` always needs a separate output.

**Time.** Count the multiply-adds first. For the benchmark (`T = 1024`, `D = 768`, `F = 2048`, 12 heads) the seven products take about 90 percent of them. A perfect RMSNorm will not save a slow matmul.

The benchmark compares you with the same layer in PyTorch, in FP32, with its built-in attention.

## In an interview

"Walk me through the time of one transformer layer" is a systems question. After this exercise you can answer it with numbers you measured.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- For the benchmark sizes, how do the multiply-adds split between attention weights, attention scores and SwiGLU?
- Which part grows fastest when `T` doubles?
- What would you change first to use this layer for generating one token at a time?
