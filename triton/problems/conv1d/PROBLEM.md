# 1D convolution

**Level:** easy   **Teaches:** runtime loops in a kernel, scalar loads, reuse through the cache

The Triton version of the CUDA kernels lab's [1D convolution](#/gym/gpu/conv1d): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Slide the short kernel `W` along the signal `A`. At each position, multiply the overlapping values and add them up. There is no padding, so `C` is shorter than `A` by `K - 1`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `N` | input |
| `W` | float32 tensor | `K` | input |
| `C` | float32 tensor | `N - K + 1` | output |
| `N` | int |  | size |
| `K` | int |  | size |

`N >= K >= 1`.

## Formula

```
C[i] = sum over k in [0, K) of A[i + k] * W[k]    for i in [0, N - K + 1)
```

`W` is not flipped. This is what deep learning libraries call convolution (strictly, cross-correlation).

## Example

```
A = [1, 2, 3, 4]
W = [1, 0, -1]

C[0] = 1*1 + 2*0 + 3*(-1) = -2
C[1] = 2*1 + 3*0 + 4*(-1) = -2
C = [-2, -2]
```

## How to think about it in Triton

One program computes a block of outputs. For each of the `K` filter taps, load the shifted block of `A` and one weight, and accumulate. `K` is a runtime value; a plain `for j in range(0, K)` works in a Triton kernel.

Neighbouring outputs read overlapping inputs, so most of those loads hit in cache. The output count is `N - K + 1`.

## Beat torch.compile

`torch.compile` lowers `conv1d` to a library convolution, which is built for many channels and large batches, not one long signal with one filter. A simple Triton loop can win here.

`gpu-gym bench conv1d` times your kernel and the baseline on the same inputs and prints the ratio.
