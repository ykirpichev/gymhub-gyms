# FP16 linear layer with a fused epilogue

**Level:** hard   **Teaches:** a fused epilogue: bias, activation and the cast in the GEMM's last step

The Triton version of the CUDA kernels lab's [FP16 linear layer with a fused epilogue](#/gym/gpu/linear_fp16): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Compute a whole linear layer in one kernel: `Y = relu(X @ W.T + b)`, with FP16 inputs and an FP16 output. `W` is stored the way PyTorch stores a layer's weight, one row per **output** feature. The sums are accumulated in FP32; the bias, the ReLU and the conversion back to FP16 happen as the result leaves the kernel, without a separate pass over memory.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float16 tensor | `M × K` | input |
| `W` | float16 tensor | `N × K` | input |
| `b` | float32 tensor | `N` | input |
| `Y` | float16 tensor | `M × N` | output |
| `M` | int |  | size |
| `N` | int |  | size |
| `K` | int |  | size |

All matrices are row-major. In every test `M`, `N` and `K` are multiples of 16. `X`, `W` and `Y` are `torch.float16` and `b` is `torch.float32`.

Results must match within `2e-3` (absolute plus relative): room for one FP16 rounding of the output, not for an FP16 accumulator.

## Formula

```
acc[m, n] = sum over k of float(X[m, k]) * float(W[n, k])      accumulated in FP32
Y[m, n]   = half(max(acc[m, n] + b[n], 0))
```

## Example

```
X = [[1, 2], [3, 4]]      W = [[0.5, 0], [0, -0.25]]      b = [1, 0.25]
X @ W.T = [[0.5, -0.5], [1.5, -1.0]]
Y = [[1.5, 0], [2.5, 0]]
```

(The tests use multiples of 16; the example is small to read.)

## How to think about it in Triton

A GEMM like `gemm_fp16`, but `W` is stored as PyTorch stores a layer's weight, one row per output, so the second operand is `tl.trans(w_tile)`. When the loop ends, add the bias, apply the ReLU and convert to FP16 before the single store. Nothing makes a second pass over memory.

## Beat torch.compile

`torch.compile` usually calls cuBLAS for the GEMM and then a fused kernel for bias plus ReLU, which reads and writes `Y` once more. Your fused epilogue saves that pass, which matters when `K` is small.

`gpu-gym bench linear_fp16` times your kernel and the baseline on the same inputs and prints the ratio.
