# Worked example: vector add

**Level:** easy   **Teaches:** checking the toolchain, the shape of a `solve` function

**Course:** read [Your first kernels](#/gym/cuda/model_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

This exercise is already solved. It adds two arrays, `C = A + B`, and exists to check that your machine can compile, run and time a kernel. Run it once before you start the others.

It is also a template to read. The file has the three parts every exercise here has: a kernel that runs once per thread, a `solve` function that launches it, and a wait at the end.

## Example

```
A = [1, 2, 3]
B = [4, 5, 6]
C = [5, 7, 9]
```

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

## How to think about it

Run the tests (**Test** on the board, or `gpu-gym test playground` in a terminal). If it passes, the setup works. Then read the solution in the editor: it shows the `solve` signature, the launch, and the bounds check. `vector_add` is the same task with the kernel body left empty.

`solve` receives GPU pointers and writes into `C`. It does not return anything.
