# Lesson: programs, blocks and masks

In CUDA you write the code of **one thread** and launch thousands of them. In Triton you write the code of **one
program**, and a program works on a whole **block** of elements at once: a vector of 1,024 values, or a 64 × 64 tile.
The compiler decides how that block is spread over the threads of a warp, how loads are vectorized and coalesced, and
when shared memory is needed. You decide what each program owns and how many programs there are.

## A first kernel

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                  # which program am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)     # the BLOCK indices I own
    mask = offs < n                              # the last block runs past the end
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)


def solve(A, B, C, N):
    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK),)              # enough programs to cover N
    add_kernel[grid](A, B, C, N, BLOCK=BLOCK)
```

Five ideas carry every kernel in this gym:

| Idea | What it means |
| ---- | ------------- |
| `tl.program_id(axis)` | the index of this program in the grid, like `blockIdx` |
| `tl.arange(0, BLOCK)` | a vector `[0, 1, ..., BLOCK − 1]`; `BLOCK` must be a power of two and a `tl.constexpr` |
| pointer + offsets | a tensor passed to a kernel arrives as a pointer to its first element; `ptr + offs` is a block of pointers |
| `mask=` | lanes where the mask is false neither load nor store; `other=` sets what a masked load returns |
| `kernel[grid](...)` | launch `grid` programs; `grid` is a tuple or a function of the meta-parameters |

## Blocks in two dimensions

A block can be a tile. Broadcasting a column of row indices against a row of column indices gives a 2D block of
offsets, and the mask is the same broadcast:

```python
rows = pid_m * BM + tl.arange(0, BM)
cols = pid_n * BN + tl.arange(0, BN)
ptrs = x_ptr + rows[:, None] * stride_row + cols[None, :]
mask = (rows[:, None] < M) & (cols[None, :] < N)
tile = tl.load(ptrs, mask=mask, other=0.0)
```

Pass **strides** (`X.stride(0)`) rather than assuming a layout: a transposed or sliced PyTorch tensor is still a valid
input, with different strides.

## Constexpr and specialization

Arguments annotated `tl.constexpr` are compile-time constants. Triton compiles a separate kernel for each value, which
is why block sizes must be constexpr (the compiler needs them to lay out registers) and why passing a different
`BLOCK` the first time costs a compilation. Plain integers like `n` are runtime values.

## Loops, reductions and atomics

A program can loop (`for k in range(0, K, BLOCK_K):`) when its share of work does not fit one block. It can reduce a
block to a scalar with `tl.sum(x, axis=0)` or `tl.max`. And programs can combine results with `tl.atomic_add`, which
is how a grid of programs sums a long vector into one number without a second launch.

## Offsets that overflow

Offsets are 32-bit integers by default. For a tensor with more than 2^31 elements, `pid * BLOCK` overflows silently.
Cast first: `pid.to(tl.int64) * BLOCK`.

## Debugging without a GPU

Set `TRITON_INTERPRET=1` and Triton runs the kernel on the CPU in NumPy, one program at a time. It is slow, but you can
`print` inside the kernel (`tl.device_print` on a GPU) and step through it with a debugger. Every exercise here can be
checked this way before you have a GPU.

## How fast is fast?

Elementwise kernels move bytes and do almost no math, so their limit is memory bandwidth: bytes moved divided by the
time. The bench prints your GB/s next to the copy peak, and `torch.compile`'s kernel for the same expression. For these
kernels `torch.compile` generates nearly the same Triton code you would, so a tie is the goal.

## Exercises in this track

[Vector add](#/gym/triton/vector_add), [ReLU](#/gym/triton/relu), [SAXPY](#/gym/triton/saxpy),
[Matrix transpose](#/gym/triton/transpose), [1D convolution](#/gym/triton/conv1d), [Sum reduction](#/gym/triton/reduction) and
[Embedding lookup](#/gym/triton/embedding). The CUDA course's
[programming-model lesson](#/gym/cuda/model_lesson) explains the hardware underneath.

## Further reading

- [Triton tutorials: vector addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html), the
  official first kernel, with a benchmark against PyTorch.
- Tillet, Kung and Cox, [Triton: an intermediate language and compiler for tiled neural network computations](https://doi.org/10.1145/3315508.3329973)
  (MAPL 2019), the paper behind the block-level model.
- [`triton.language` reference](https://triton-lang.org/main/python-api/triton.language.html), every `tl.` function.
