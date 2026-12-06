# Lesson: one program per row

Softmax, RMSNorm, LayerNorm, rotary embeddings and cross-entropy share a shape: each output row depends on **one
input row**, and the row needs a reduction (a max, a sum of squares) before the elementwise part. The natural Triton
mapping is one program per row: the grid is `(rows,)`, and the program loads its row, reduces it, and writes it back.

## The whole row in one block

When a row fits in registers (up to a few thousand values), load it once:

```python
@triton.jit
def softmax_kernel(x_ptr, y_ptr, stride, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=float("-inf"))
    x = x - tl.max(x, axis=0)                  # stable: the largest exponent is 0
    e = tl.exp(x)
    tl.store(y_ptr + row * stride + offs, e / tl.sum(e, axis=0), mask=mask)
```

`BLOCK = triton.next_power_of_2(cols)` covers the row; the mask hides the padding. Each element is read once and
written once, the minimum, so the kernel is bound by memory bandwidth.

## The value of `other=`

Masked lanes still take part in the reductions. Choose `other` so they cannot change the result:

| Reduction | Safe `other` |
| --------- | ------------ |
| max (softmax) | `-inf` (and then `exp(-inf) = 0` adds nothing to the sum) |
| sum, sum of squares (RMSNorm) | `0.0` |
| min | `+inf` |

Loading 0 for a softmax row of negative logits makes the padding the maximum, a classic wrong answer.

## Numerics

- **Subtract the max** before `exp`, or large logits overflow to `inf`.
- **Accumulate in FP32** even when the inputs are BF16 or FP16: `x.to(tl.float32)` after the load.
- **Divide by the true count** (`cols`), not by `BLOCK`, in means and RMS.
- Compute `tl.rsqrt(mean_sq + eps)` once per row, then multiply.

## How many warps?

`num_warps` sets how many warps share a program's block. A 4,096-wide FP32 row over 4 warps is 32 values per
thread; over 8 warps, 16. More warps means fewer registers per thread and more parallel loads, up to the point where
the reduction across warps costs more than it saves. Try 4, 8 and 16 for long rows.

## Rows that do not fit

A vocabulary of 128K logits does not fit one block. Walk the row in chunks with a loop, and carry the reduction
across chunks. For a max-then-sum like softmax or cross-entropy, use the **online** form: keep a running max `m` and
a running sum `s`, and rescale `s` by `exp(m_old − m_new)` when the max grows. One pass over the row then gives both,
and a second pass (or none, for cross-entropy's loss) writes the output.

```mermaid
flowchart LR
    A["chunk 1: m, s"] --> B["chunk 2: m = max(m, max2); s = s * exp(m_old - m) + sum(exp(x2 - m))"]
    B --> C["... last chunk"] --> D["loss = log(s) + m - x[target]"]
```

## Fusing the elementwise work

The benefit of writing these by hand is fusion: the residual add, the weight multiply, a cast to the output dtype, a
dropout mask, all happen on values already in registers, so they cost no extra memory traffic. `torch.compile` also
fuses pointwise ops into reductions like these, so on the single-op exercises the target is to match it.

## Exercises in this track

[Row softmax](#/gym/triton/row_softmax), [RMSNorm](#/gym/triton/rms_norm), [Fused SwiGLU](#/gym/triton/swiglu),
[Rotary embeddings (RoPE)](#/gym/triton/rope) and [Cross-entropy](#/gym/triton/cross_entropy).

## Further reading

- [Triton tutorials: fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) and
  [layer normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html).
- Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018), the
  running-max trick.
- The [Liger Kernel](https://github.com/linkedin/Liger-Kernel) repository, production Triton kernels for RMSNorm,
  RoPE, SwiGLU and fused linear cross-entropy.
