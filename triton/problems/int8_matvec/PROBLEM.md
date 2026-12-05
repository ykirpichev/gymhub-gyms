# Int8 weight matvec

**Level:** medium   **Teaches:** mixed dtypes in one kernel, a matrix-vector product as a bandwidth problem

The Triton version of the CUDA kernels lab's [Int8 weight matvec](#/gym/gpu/int8_matvec): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Multiply a weight matrix stored as **int8**, with one FP32 scale per row, by an FP16 vector, and write the FP32 result. This is the inner loop of a weight-quantized LLM decoding one token at a time: the weights are read once per token, so storing them in 8 bits instead of 16 cuts the time almost in half.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `W` | int8 tensor | `N × K` | input |
| `scale` | float32 tensor | `N` | input |
| `x` | float16 tensor | `K` | input |
| `y` | float32 tensor | `N` | output |
| `N` | int |  | size |
| `K` | int |  | size |

`W` is row-major: row `n` holds the weights of output `n`, as in `nn.Linear`. `W` is `torch.int8`, `x` is `torch.float16`, and `scale` and `y` are `torch.float32`.

## Formula

```
y[n] = scale[n] * sum over k of float(W[n, k]) * float(x[k])     accumulated in FP32
```

## Example

```
W = [[1, -2, 3], [127, 0, -127]]   scale = [0.5, 0.01]   x = [1, 0.5, -1]
y = [0.5 * (1 - 1 - 3), 0.01 * (127 + 127)] = [-1.5, 2.54]
```

## How to think about it in Triton

One program per block of rows. Loop over `K` in blocks: load an int8 tile of `W` and a block of `x`, convert both to float32, multiply and sum along the row. Multiply by the per-row scales at the end. The int8 weights are a quarter of the bytes of FP32 weights, which is the whole point.

## Beat torch.compile

Eager PyTorch converts `W` to a full float copy before the product, which moves several times more bytes. `torch.compile` may fuse the conversion into the reduction. A kernel that reads each int8 weight once should beat eager clearly and tie or beat compiled.

`gpu-gym bench int8_matvec` times your kernel and the baseline on the same inputs and prints the ratio.
