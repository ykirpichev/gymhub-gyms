# Worked example: vector add

**Level:** easy   **Teaches:** checking the toolchain, the shape of a `solve` function

**Course:** read [Your first kernels](#/gym/cuda/model_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

This exercise is already solved. It computes `C = A + B` in CUDA, and exists to check that this machine can compile, run and time a kernel.

## Arguments

| Name | Type           | Shape | Role   |
| ---- | -------------- | ----- | ------ |
| `A`  | `const float*` | `N`   | input  |
| `B`  | `const float*` | `N`   | input  |
| `C`  | `float*`       | `N`   | output |
| `N`  | `int`          |       | size   |

## Formula

```
C[i] = A[i] + B[i]    for i in [0, N)
```

## Example

```
A = [1, 2, 3]
B = [4, 5, 6]
C = [5, 7, 9]
```

## How to think about it

Run the tests (**Test** on the board, or `gpu-gym test playground` in a terminal). If it passes, the setup works. Then read the solution in the editor: it shows the `solve` signature, the launch, and the bounds check. `vector_add` is the same task with the kernel body left empty.

`solve` receives GPU pointers and writes into `C`. It does not return anything.
