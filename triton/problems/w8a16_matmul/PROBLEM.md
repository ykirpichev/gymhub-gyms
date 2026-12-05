# Int8-weight matmul (W8A16)

**Level:** hard   **Teaches:** weight-only quantization: dequantizing inside the GEMM loop, per-channel scales in the epilogue

## Task

A linear layer whose weights are stored as int8 with one FP32 scale per output channel, as in weight-only quantized LLM inference. Compute `Y = X @ (Wq * scale[:, None]).T` with FP16 activations and an FP16 output.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float16 tensor | `M × K` | input |
| `Wq` | int8 tensor | `N × K` | input |
| `scale` | float32 tensor | `N` | input |
| `Y` | float16 tensor | `M × N` | output |
| `M` | int |  | size |
| `N` | int |  | size |
| `K` | int |  | size |

## Formula

```
Y[m, n] = scale[n] * sum over k of X[m, k] * Wq[n, k]
```

## Example

```
X = [[1, 2]]   Wq = [[10, -20], [3, 4]]   scale = [0.1, 0.5]
Y = [[0.1 * (10 - 40), 0.5 * (3 + 8)]] = [[-3, 5.5]]
```

## How to think about it in Triton

Load int8 tiles of `Wq`, convert them to FP16 in registers (every int8 value is exact in FP16), and feed `tl.dot` as in `linear_fp16`. Because the scale belongs to the output column, it factors out of the sum: multiply the FP32 accumulator by `scale[offs_n]` once, after the loop. The weights cross memory as int8, a quarter of FP32 and half of FP16.

The benchmark shape is a decoding step: `M = 64` rows and a large weight. That is memory-bound on the weights, so bytes of `Wq` decide the time.

## Beat torch.compile

The usual PyTorch code dequantizes `Wq` to a full FP16 matrix and then calls a GEMM. `torch.compile` does not always fuse the dequantization into the matmul, so the FP16 weight is written and read again. Reading int8 weights straight into the GEMM loop moves about a third of those bytes.

`gpu-gym bench w8a16_matmul` times your kernel and the baseline on the same inputs and prints the ratio.
