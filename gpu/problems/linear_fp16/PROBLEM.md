# FP16 linear layer with a fused epilogue

**Level:** hard   **Teaches:** Tensor Core GEMM with staged tiles, the epilogue, fusing bias, activation and conversion

**Course:** read [Tensor Cores and modern GPUs](#/gym/cuda/architectures_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Compute a whole neural network layer in one kernel: `Y = relu(X @ W.T + b)`. That is a matrix multiply, plus a bias per output feature, with negative results set to 0. Inputs and output are FP16, and the sums are kept in FP32.

You could write a separate kernel for each step, but each one would read and write the whole result again. Instead, finish every number while it is still in a register: multiply, add the bias, apply ReLU, convert to FP16, and write it once. This is called a fused epilogue.

`W` is stored the way PyTorch stores a layer's weight, one row per **output** feature.

## Example

```
X = [[1, 2],      W = [[0.5,  0   ],      b = [1, 0.25]
     [3, 4]]           [0,   -0.25]]

multiply:   X @ W.T = [[0.5, -0.5 ],
                       [1.5, -1.0 ]]
add b:                [[1.5, -0.25],
                       [2.5, -0.75]]
ReLU:             Y = [[1.5,  0   ],
                       [2.5,  0   ]]
```

The tests use multiples of 16; the example is small to read.

## Arguments

| Name | Type            | Shape   | Role   |
| ---- | --------------- | ------- | ------ |
| `X`  | `const __half*` | `M × K` | input  |
| `W`  | `const __half*` | `N × K` | input  |
| `b`  | `const float*`  | `N`     | input  |
| `Y`  | `__half*`       | `M × N` | output |
| `M`  | `int`           |         | size   |
| `N`  | `int`           |         | size   |
| `K`  | `int`           |         | size   |

All matrices are row-major. In every test `M`, `N` and `K` are multiples of 16.

Results must match within `2e-3` (absolute plus relative): room for one FP16 rounding of the output, not for an FP16 accumulator.

## Formula

```
acc[m, n] = sum over k of float(X[m, k]) * float(W[n, k])      accumulated in FP32
Y[m, n]   = half(max(acc[m, n] + b[n], 0))
```

## How to think about it

This is `gemm_fp16` with two changes, and each is a lesson.

**The second operand is already transposed.** `W[n, k]` is the element `B[k, n]` of the textbook `C = A B`. Reading `W` along its rows walks along `K`, which is what the inner loop wants: nothing has to be transposed. With WMMA, declare the B fragment `wmma::col_major` and load it from `W + n0 * K + k0` with leading dimension `K`.

**The epilogue.** After the last K step each warp holds its tile of the result in an FP32 accumulator fragment. A separate bias kernel, ReLU kernel and conversion kernel would each read and write `M × N` values again; done here, they cost a few instructions per element on data that is already in registers. Store the accumulator to a small buffer (shared memory, 256 floats per warp), then each lane adds `b[n]`, applies `fmaxf(·, 0)`, converts with `__float2half` and writes `Y`. The output is half the size of an FP32 result, so fusing also halves the write traffic.

Then make it fast, in this order:

1. One warp per 16 × 16 output tile, fragments loaded straight from global memory (the baseline; it passes).
2. A block tile (for example 64 × 64) whose `X` and `W` tiles for one K step are staged in shared memory once and read by all warps of the block.
3. Each warp owns several output tiles (2 × 2 or 2 × 4 accumulator fragments) and reuses each loaded fragment against several others.
4. Two stages in shared memory, filled with asynchronous copies while the warps multiply (`cp.async`, or `cuda::memcpy_async` with a `cuda::pipeline`).

## Targets

`gpu-gym bench linear_fp16` prints your TFLOP/s and the time of the PyTorch reference, which is an **FP32** cuBLAS GEMM plus the bias and ReLU (no Tensor Cores).

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case |
| Silver | As fast as the FP32 reference on the benchmark (`4096 × 4096 × 4096`) |
| Gold | At least 3 times faster than the FP32 reference |

To see how far the hardware goes, time `torch.relu(X @ W.T + b)` on FP16 tensors on the same GPU: that is cuBLAS on Tensor Cores.

## In an interview

"How would you fuse the bias and activation into the matmul?" is a standard question about inference kernels.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- What does fusing the epilogue save, in bytes per output element?
- Why accumulate in FP32 when both the inputs and the output are FP16?
- Which lane of the warp holds which element of the accumulator, and why does the epilogue need to know?
