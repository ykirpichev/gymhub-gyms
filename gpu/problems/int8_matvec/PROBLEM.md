# Int8 weight matvec

**Level:** medium   **Teaches:** mixed-type loads, dequantization in registers, memory-bound GEMV with 4× fewer weight bytes

**Course:** read [Tensor Cores and modern GPUs](#/gym/cuda/architectures_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Multiply a matrix by a vector, with the matrix stored in a quarter of the space FP32 would take. Every weight is a small whole number from -127 to 127 in one byte (**int8**), and every row has one `scale` that turns those numbers back into real weights: real weight = `scale[n] * W[n, k]`.

Language models are often run this way. To generate one token, the GPU reads all the weights once, so time goes into reading, and half the bytes of FP16 means about half the time. `x` is FP16, and the result `y` is FP32.

## Example

```
W     = [[  1, -2,    3],        scale = [0.5, 0.01]
         [127,  0, -127]]        x     = [1, 0.5, -1]

row 0:   1*1   + (-2)*0.5 + 3*(-1)      = -3       times 0.5   = -1.5
row 1:   127*1 + 0*0.5    + (-127)*(-1) = 254      times 0.01  = 2.54

y = [-1.5, 2.54]
```

The scale is applied once per row, to the finished sum.

## Arguments

| Name    | Type            | Shape   | Role   |
| ------- | --------------- | ------- | ------ |
| `W`     | `const int8_t*` | `N × K` | input  |
| `scale` | `const float*`  | `N`     | input  |
| `x`     | `const __half*` | `K`     | input  |
| `y`     | `float*`        | `N`     | output |
| `N`     | `int`           |         | size   |
| `K`     | `int`           |         | size   |

`W` is row-major: row `n` holds the weights of output `n`, as in `nn.Linear`.

## Formula

```
y[n] = scale[n] * sum over k of float(W[n, k]) * float(x[k])     accumulated in FP32
```

## How to think about it

Start from `matvec`: one warp (or block) per row, lanes striding along `K` so loads coalesce, then a warp-shuffle reduction. Three things change:

1. **Mixed types.** Convert each weight with `(float)W[...]` and each input with `__half2float(x[...])`, multiply and add in FP32. Apply `scale[n]` once, after the reduction, not to every product.
2. **Bytes.** The matrix now takes one byte per weight, so reading it at full bandwidth needs wide loads: a lane that loads one `int8_t` at a time issues 4 times the instructions of the float version. Load 4 weights as one `int` (or 16 as an `int4`/`uint4` vector) and unpack them in registers. `x` is small and reused by every row: read it from L1/L2 or stage it in shared memory.
3. **The roofline.** The benchmark moves about `N × K` bytes, so the bound is a quarter of an FP32 matvec of the same shape. Compare your GB/s with `gpu-gym bench`'s copy peak.

## In an interview

Weight-only quantization questions test whether you know decoding is memory-bound and what the dequantization costs.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why does int8 storage speed up batch-1 decoding, but not a large-batch prefill?
- How would you change the kernel for int4 weights packed two per byte, with a scale per group of 128?
- Where would you apply a zero point for asymmetric quantization, and what does it cost per element?
- At what batch size would you switch from this GEMV to a GEMM kernel?
