# Channels last

**Level:** medium   **Teaches:** strided access in two directions, shared-memory staging, choosing a tile for the shape

**Course:** read [The memory hierarchy](#/gym/cuda/memory_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

`X` holds a batch of images in **NCHW** order: batch, channel, row, column. Write the same values to `Y` in **NHWC** order, where the channels of one pixel sit next to each other. This is `X.permute(0, 2, 3, 1).contiguous()`, the conversion every convolution library does when a model switches to the `channels_last` memory format.

## Arguments

| Name | Type           | Shape           | Role   |
| ---- | -------------- | --------------- | ------ |
| `X`  | `const float*` | `N × C × H × W` | input  |
| `Y`  | `float*`       | `N × H × W × C` | output |
| `N`  | `int`          |                 | size   |
| `C`  | `int`          |                 | size   |
| `H`  | `int`          |                 | size   |
| `W`  | `int`          |                 | size   |

Both are flat, row-major arrays. `C` ranges from 1 to 1024, and `H × W` from 1 to about 50,000. None of the sizes needs to be a multiple of anything.

## Formula

```
Y[((n * H + h) * W + w) * C + c] = X[((n * C + c) * H + h) * W + w]
```

## Example

```
N = 1, C = 3, H = 2, W = 2

X = [ 1  2  3  4 |  5  6  7  8 |  9 10 11 12 ]      three channel planes
Y = [ 1  5  9 |  2  6 10 |  3  7 11 |  4  8 12 ]    four pixels
```

## How to think about it

Fix one image. With `P = H × W` pixels, the input is a `C × P` matrix (one row per channel) and the output is the `P × C` matrix: **this is a transpose of a rectangular matrix**, once per image. Everything you learned in `transpose` applies, with one new difficulty: the two sides can be extremely unequal. An RGB image has `C = 3` and `P = 50,176`; the last stage of a ResNet has `C = 1024` and `P = 49`.

One thread per output element is correct and slow. Consecutive threads write consecutive addresses of `Y` (coalesced), but they read addresses of `X` that are `P` floats apart: every lane of a warp touches its own 32-byte sector, so the kernel moves 8 times the bytes it needs on the read side.

The fix is the same as for the transpose: let a block read a tile of the `C × P` matrix **along its rows** into shared memory, and write it out **along the rows of the transposed tile**. Now both global accesses are coalesced, and the strided access happens in shared memory, where it only costs if it causes bank conflicts.

Think about the tile shape before you code. A 32 × 32 tile is fine when both `C` and `P` are large. When `C` is 3 or 4, a tile of `C × 256` pixels fills the block's warps better. When `C` is small you can even skip shared memory: a thread that owns one pixel reads its `C` values (each load of the warp is coalesced, because neighbouring threads own neighbouring pixels) and writes them next to each other.

## Targets

`gpu-gym bench nchw_to_nhwc` prints your memory rate as a share of this GPU's copy peak, and the time of the PyTorch reference.

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case |
| Silver | At most 1.5 times the time of the PyTorch reference on the benchmark shape (`32 × 256 × 56 × 56`) |
| Gold | As fast as the PyTorch reference, or faster. Then aim for 70% of the copy peak |

## In an interview

Layout conversion is a favourite "simple kernel, where is the time going?" question.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why is the naive kernel slow on the read side but not on the write side? What if you index threads by input element instead?
- How does the best tile shape change between `C = 3` and `C = 1024`?
- Where do bank conflicts appear in your shared-memory tile, and how did you remove them?
