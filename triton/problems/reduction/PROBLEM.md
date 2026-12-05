# Sum reduction

**Level:** medium   **Teaches:** `tl.sum`, atomics, zeroing an output from `solve`

The Triton version of the CUDA kernels lab's [Sum reduction](#/gym/gpu/reduction): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Add up every element of `A` and write the total to `out[0]`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `N` | input |
| `out` | float32 tensor | `1` | output |
| `N` | int |  | size |

`N >= 1`. `out` holds a single float. It is not zeroed before your call.

## Formula

```
out[0] = A[0] + A[1] + ... + A[N - 1]
```

Float32 addition is not associative, so a parallel sum can differ slightly from a sequential one. The checker allows `atol = 1e-1` and `rtol = 1e-2`. That still rejects a result that drops part of the vector.

## Example

```
A = [1, 2, 3, 4]
pairwise:  (1 + 2) + (3 + 4) = 3 + 7 = 10
out = [10]
```

## How to think about it in Triton

Each program sums one block with `tl.sum(x, axis=0)` and adds its partial sum to the single output with `tl.atomic_add`. Masked lanes must load `0.0`, not garbage.

Because programs add to `out`, it must start at zero: call `out.zero_()` in `solve` before the launch.

## Beat torch.compile

`A.sum()` under `torch.compile` is a well-tuned split reduction. One atomic per block is close to it for large `N`; to match it, make each program sum several blocks in a loop so there are fewer atomics.

`gpu-gym bench reduction` times your kernel and the baseline on the same inputs and prints the ratio.
